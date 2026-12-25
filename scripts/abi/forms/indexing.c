// Parity forms for indexing (included via forms.inc; metadata parsed by parity.py).

// FORM: slice seeds=1 rank=2..2 param=-
X_FORM(f_slice,mlx_slice(&y,x,(int[]){0,0},2,r->dims,2,(int[]){1,1},2,s))

// FORM: slice_update seeds=2 rank=2..2 param=-
XB_FORM(f_slice_update,mlx_slice_update(&y,x,b,(int[]){0,0},2,r->dims,2,(int[]){1,1},2,s))

// FORM: where seeds=2 rank=2..2 param=-
static void f_where(const row *r) {
    mlx_array x=in(r,0),b=in(r,1),mask=host_mask(r);
    RUN(mlx_where(&y,mask,x,b,s));
    release(mask); release(x); release(b);
}

// The layouts of (condition, x, y), one per branch of stock's choice (ternary.h get_ternary_op_type).
static const enum operand_layout where_layouts[][3]={
    {DENSE,DENSE,DENSE}, {SCALAR,SCALAR,SCALAR}, {DENSE,SCALAR,DENSE}, {DENSE,DENSE,SCALAR},
    {DENSE,SCALAR,SCALAR}, {SCALAR,DENSE,DENSE}, {TRANSPOSED,TRANSPOSED,TRANSPOSED},
    {DENSE,TRANSPOSED,DENSE}, {REVERSED,REVERSED,REVERSED}, {STEP2,DENSE,OFFSET1},
    {BCAST_FIRST,BCAST_SECOND,BCAST_LAST}, {TRANSPOSED,SCALAR,TRANSPOSED}, {OFFSET1,OFFSET1,OFFSET1}};

// param: a row of where_layouts; + 20 broadcasts all three to the row's shape first; + 40 takes a
// uint8 condition and an int32 y, so stock casts both.
static mlx_array where_operands(const row *r,mlx_array v[3]) {
    const enum operand_layout *l=where_layouts[r->param%20];
    bool cast=r->param>=40;
    note_input(r,r->dt);
    mlx_dtype dts[3]={cast ? MLX_UINT8 : MLX_BOOL,r->dt,cast ? MLX_INT32 : r->dt};
    for(int k=0;k<3;k++) {
        v[k]=make_operand(dts[k],r->dims,r->rank,r->seeds[0]+k,l[k]);
        if(r->param/20==1) OK(mlx_broadcast_to(&v[k],v[k],r->dims,(size_t)r->rank,s));
    }
    return v[0];
}

// FORM: where_layout seeds=1 rank=1..6 param=0..12,20..32,40..52
static void f_where_layout(const row *r) {
    mlx_array v[3];
    where_operands(r,v);
    RUN(mlx_where(&y,v[0],v[1],v[2],s));
    for(int k=0;k<3;k++) release(v[k]);
}

// where on transposed x and y (param 0: and a transposed condition; 1: a dense one), then the sum of
// all elements: stock sums in memory order, so a wrong layout of where's result changes the bits.
// FORM: where_sum seeds=1 rank=2..2 param=0,1
static void f_where_sum(const row *r) {
    note_input(r,r->dt);
    const int t[2]={r->dims[1],r->dims[0]};
    mlx_array v[3],w=mlx_array_new();
    v[0]=make_operand(MLX_BOOL,r->dims,2,r->seeds[0],r->param ? DENSE : TRANSPOSED);
    for(int k=1;k<3;k++) {
        mlx_array base=make_with(r->dt,t,2,r->seeds[0]+k,signed_value);
        v[k]=mlx_array_new();
        OK(mlx_transpose(&v[k],base,s));
        release(base);
    }
    OK(mlx_where(&w,v[0],v[1],v[2],s));
    RUN(mlx_sum(&y,w,false,s));
    release(w);
    for(int k=0;k<3;k++) release(v[k]);
}

// FORM: where_strides seeds=1 rank=1..6 param=0..12,20..32,40..52
static void f_where_strides(const row *r) {
    mlx_array v[3];
    where_operands(r,v);
    OK(mlx_where(&y,v[0],v[1],v[2],s));
    emit_strides(r->id,y);
    for(int k=0;k<3;k++) release(v[k]);
}

// param 0: a size-0 dim against size 1; 1: a size-0 dim in all three; 2: shapes that do not broadcast.
// FORM: where_edge seeds=0 rank=0..0 param=0..2
static void f_where_edge(const row *r) {
    mlx_array c=make_raw(MLX_BOOL,(int[]){0,r->param==0 ? 1 : 3},2,1);
    mlx_array x=make_raw(r->dt,(int[]){r->param==1 ? 0 : 1,3},2,2),b=make_raw(r->dt,(int[]){3},1,3);
    if(r->param==2) {
        mlx_array bad=make_raw(r->dt,(int[]){4},1,4);
        mlx_set_error_handler(ignore_error,NULL,NULL);
        REFUSAL(mlx_where(&y,c,x,bad,s));
        mlx_set_error_handler(report_error,NULL,NULL);
        release(bad);
    } else RUN_EMPTY(mlx_where(&y,c,x,b,s));
    release(c); release(x); release(b);
}

// Index forms: x is the row dtype, the indices are an int32 ramp (seeds[1]) of the same shape.
static void take_form(const row *r,int which) {
    mlx_array x=in(r,0),i=make(MLX_INT32,r->dims,r->rank,r->seeds[1]);
    if(which==0) RUN(mlx_take(&y,x,i,s));
    else if(which==1) RUN(mlx_take_axis(&y,x,i,1,s));
    else RUN(mlx_take_along_axis(&y,x,i,1,s));
    release(x); release(i);
}

// FORM: take seeds=2 rank=2..2 param=-
static void f_take(const row *r) { take_form(r,0); }

// FORM: take_axis seeds=2 rank=2..2 param=-
static void f_take_axis(const row *r) { take_form(r,1); }

// FORM: take_along_axis seeds=2 rank=2..2 param=-
static void f_take_along_axis(const row *r) { take_form(r,2); }

// Unique indices per row, so scatter results don't depend on the GPU's atomic order.
static void scatter_form(const row *r,int which) {
    mlx_array x=in(r,0),updates=RAMP(r->dt,r->seeds[1],2,2);
    mlx_array idx=mlx_array_new_data((int32_t[]){0,1,1,0},(int[]){2,2},2,MLX_INT32);
    mlx_array start=mlx_array_new_data((int32_t[]){0},(int[]){1},1,MLX_INT32);
    if(which==0) RUN(mlx_put_along_axis(&y,x,idx,updates,1,s));
    else if(which==1) RUN(mlx_scatter_add_axis(&y,x,idx,updates,1,s));
    else RUN(mlx_slice_update_dynamic(&y,x,updates,start,axis1,1,s));
    release(x); release(updates); release(idx); release(start);
}

// FORM: put_along_axis seeds=2 rank=2..2 param=-
static void f_put_along_axis(const row *r) { scatter_form(r,0); }

// FORM: scatter_add_axis seeds=2 rank=2..2 param=-
static void f_scatter_add_axis(const row *r) { scatter_form(r,1); }

// FORM: slice_update_dynamic seeds=2 rank=2..2 param=-
static void f_slice_update_dynamic(const row *r) { scatter_form(r,2); }

// FORM: slice_dynamic seeds=1 rank=1..4 param=0..9
static void f_slice_dynamic(const row *r) {
    mlx_array x=signed_in(r,0);
    if(r->param==0){
        mlx_array st=mlx_array_new_data((int32_t[]){5},(int[]){1},1,MLX_INT32);
        RUN(mlx_slice_dynamic(&y,x,st,(int[]){0},1,(int[]){6},1,s));
        release(st);
    }else if(r->param==1){
        mlx_array st=mlx_array_new_data((int64_t[]){2,3},(int[]){2},1,MLX_INT64);
        RUN(mlx_slice_dynamic(&y,x,st,(int[]){0,1},2,(int[]){3,4},2,s));
        release(st);
    }else if(r->param==2){
        mlx_array st=mlx_array_new_data((int16_t[]){2},(int[]){1},0,MLX_INT16);
        RUN(mlx_slice_dynamic(&y,x,st,(int[]){-2},1,(int[]){3,8},2,s));
        release(st);
    }else if(r->param==3){
        mlx_array st=mlx_array_new_data((uint8_t[]){0},(int[]){0},1,MLX_UINT8);
        RUN(mlx_slice_dynamic(&y,x,st,(int[]){0},0,(int[]){3,5},2,s));
        release(st);
    }else if(r->param==4){
        mlx_array xt=mlx_array_new(), st_raw=mlx_array_new_data((uint32_t[]){1,9,2,8},(int[]){4},1,MLX_UINT32), st=mlx_array_new();
        OK(mlx_transpose_axes(&xt,x,(int[]){1,0},2,s));
        OK(mlx_slice(&st,st_raw,(int[]){0},1,(int[]){4},1,(int[]){2},1,s));
        RUN(mlx_slice_dynamic(&y,xt,st,(int[]){0,1},2,(int[]){4,3},2,s));
        release(st); release(st_raw); release(xt);
    }else if(r->param==5){
        mlx_array st=mlx_array_new_data((uint64_t[]){1,2},(int[]){2},1,MLX_UINT64);
        RUN(mlx_slice_dynamic(&y,x,st,(int[]){0,2},2,(int[]){2,5,4},3,s));
        release(st);
    }else if(r->param==6){
        mlx_array xt=mlx_array_new(), st=mlx_array_new_data((int8_t[]){1,2,1,2},(int[]){4},1,MLX_INT8);
        OK(mlx_transpose_axes(&xt,x,(int[]){0,2,1,3},4,s));
        RUN(mlx_slice_dynamic(&y,xt,st,(int[]){0,1,2,3},4,(int[]){1,2,2,2},4,s));
        release(st); release(xt);
    }else if(r->param==7){
        mlx_array st=mlx_array_new_data((uint16_t[]){2},(int[]){1},1,MLX_UINT16);
        RUN_EMPTY(mlx_slice_dynamic(&y,x,st,(int[]){0},1,(int[]){0,4},2,s));
        release(st);
    }else if(r->param==8){
        mlx_array st=mlx_array_new_data((int32_t[]){2,1},(int[]){2},1,MLX_INT32);
        RUN(mlx_slice_dynamic(&y,x,st,(int[]){1,0},2,(int[]){4,5},2,s));
        release(st);
    }else{
        mlx_array st=mlx_array_new_data((int32_t[]){2,1},(int[]){2},1,MLX_INT32);
        RUN(mlx_slice_dynamic(&y,x,st,(int[]){0,1},2,(int[]){3,4},2,s));
        release(st);
    }
    release(x);
}

// FORM: slice_update_dynamic_ext seeds=2 rank=1..4 param=0..9
static void f_slice_update_dynamic_ext(const row *r) {
    if(r->param==4){
        note_input(r,r->dt);
        mlx_array sc=make_with(r->dt,(int[]){1},0,r->seeds[0],signed_value), src=mlx_array_new();
        OK(mlx_broadcast_to(&src,sc,r->dims,r->rank,s));
        mlx_array upd=make_with(r->dt,(int[]){2,3},2,r->seeds[1],signed_value);
        mlx_array st=mlx_array_new_data((uint32_t[]){1,2},(int[]){2},1,MLX_UINT32);
        RUN(mlx_slice_update_dynamic(&y,src,upd,st,(int[]){0,1},2,s));
        release(st); release(upd); release(src); release(sc);
        return;
    }
    if(r->param==5){
        note_input(r,r->dt);
        mlx_array row_v=make_with(r->dt,(int[]){r->dims[1]},1,r->seeds[0],signed_value), src=mlx_array_new();
        OK(mlx_broadcast_to(&src,row_v,r->dims,r->rank,s));
        mlx_array upd=make_with(r->dt,(int[]){2,3},2,r->seeds[1],signed_value);
        mlx_array st=mlx_array_new_data((uint16_t[]){3,2},(int[]){2},1,MLX_UINT16);
        RUN(mlx_slice_update_dynamic(&y,src,upd,st,(int[]){0,1},2,s));
        release(st); release(upd); release(src); release(row_v);
        return;
    }
    mlx_array x=signed_in(r,0);
    if(r->param==0){
        mlx_array upd=make_with(r->dt,(int[]){5},1,r->seeds[1],signed_value);
        mlx_array st=mlx_array_new_data((int32_t[]){4},(int[]){1},1,MLX_INT32);
        RUN(mlx_slice_update_dynamic(&y,x,upd,st,(int[]){0},1,s));
        release(st); release(upd);
    }else if(r->param==1){
        mlx_array xt=mlx_array_new(), u_raw=make_with(r->dt,(int[]){3,4},2,r->seeds[1],signed_value), ut=mlx_array_new();
        mlx_array st_raw=mlx_array_new_data((int64_t[]){2,9,1,8},(int[]){4},1,MLX_INT64), st=mlx_array_new();
        OK(mlx_transpose_axes(&xt,x,(int[]){1,0},2,s));
        OK(mlx_transpose_axes(&ut,u_raw,(int[]){1,0},2,s));
        OK(mlx_slice(&st,st_raw,(int[]){0},1,(int[]){4},1,(int[]){2},1,s));
        RUN(mlx_slice_update_dynamic(&y,xt,ut,st,(int[]){0,1},2,s));
        release(st); release(st_raw); release(ut); release(u_raw); release(xt);
    }else if(r->param==2){
        mlx_array upd=make_with(r->dt,(int[]){1},0,r->seeds[1],signed_value);
        mlx_array st=mlx_array_new_data((uint8_t[]){2},(int[]){1},0,MLX_UINT8);
        RUN(mlx_slice_update_dynamic(&y,x,upd,st,(int[]){-2},1,s));
        release(st); release(upd);
    }else if(r->param==3){
        mlx_array upd=make_with(r->dt,(int[]){3},1,r->seeds[1],signed_value);
        mlx_array st=mlx_array_new_data((int16_t[]){2},(int[]){1},1,MLX_INT16);
        RUN(mlx_slice_update_dynamic(&y,x,upd,st,(int[]){1},1,s));
        release(st); release(upd);
    }else if(r->param==6){
        mlx_array xt=mlx_array_new(), upd=make_with(r->dt,(int[]){1,2,2,2},4,r->seeds[1],signed_value);
        mlx_array st=mlx_array_new_data((int8_t[]){1,2,1,2},(int[]){4},1,MLX_INT8);
        OK(mlx_transpose_axes(&xt,x,(int[]){0,2,1,3},4,s));
        RUN(mlx_slice_update_dynamic(&y,xt,upd,st,(int[]){0,1,2,3},4,s));
        release(st); release(upd); release(xt);
    }else if(r->param==7){
        mlx_array upd=make_with(MLX_INT32,(int[]){2,3},2,r->seeds[1],signed_value);
        mlx_array st=mlx_array_new_data((uint64_t[]){1,3},(int[]){2},1,MLX_UINT64);
        RUN(mlx_slice_update_dynamic(&y,x,upd,st,(int[]){0,1},2,s));
        release(st); release(upd);
    }else if(r->param==8){
        mlx_array upd=make_with(r->dt,(int[]){0,4},2,r->seeds[1],signed_value);
        mlx_array st=mlx_array_new_data((int32_t[]){1},(int[]){1},1,MLX_INT32);
        RUN(mlx_slice_update_dynamic(&y,x,upd,st,(int[]){0},1,s));
        release(st); release(upd);
    }else{
        mlx_array upd=make_with(r->dt,(int[]){3,4},2,r->seeds[1],signed_value);
        mlx_array st=mlx_array_new_data((int32_t[]){0},(int[]){0},1,MLX_INT32);
        RUN(mlx_slice_update_dynamic(&y,x,upd,st,(int[]){0},0,s));
        release(st); release(upd);
    }
    release(x);
}

// FORM: slice_dynamic_refusals seeds=2 rank=2..2 param=-
static void f_slice_dynamic_refusals(const row *r) {
    mlx_array src=in(r,0), out=mlx_array_new();
    mlx_array upd=make(r->dt,(int[]){1,2},2,r->seeds[1]);
    mlx_array upd_big1=make(r->dt,(int[]){9},1,r->seeds[1]);
    mlx_array upd_big2=make(r->dt,(int[]){1,9},2,r->seeds[1]);
    mlx_array st1=mlx_array_new_data((int32_t[]){1},(int[]){1},1,MLX_INT32);
    mlx_array st2=mlx_array_new_data((int32_t[]){1,0},(int[]){2},1,MLX_INT32);
    mlx_array st3=mlx_array_new_data((int32_t[]){1,0,0},(int[]){3},1,MLX_INT32);
    mlx_array st_f=mlx_array_new_data((float[]){1.0f},(int[]){1},1,MLX_FLOAT32);
    mlx_array st_b=mlx_array_new_data((bool[]){true},(int[]){1},1,MLX_BOOL);
    mlx_array st_2d=mlx_array_new_data((int32_t[]){1},(int[]){1,1},2,MLX_INT32);
    mlx_set_error_handler(ignore_error,NULL,NULL);
    int32_t refused[14];
    refused[0]=mlx_slice_dynamic(&out,src,st3,(int[]){0,0,0},3,(int[]){1,1},2,s)!=0;
    refused[1]=mlx_slice_dynamic(&out,src,st2,(int[]){0},1,(int[]){1,1},2,s)!=0;
    refused[2]=mlx_slice_dynamic(&out,src,st1,(int[]){3},1,(int[]){1,1},2,s)!=0;
    refused[3]=mlx_slice_dynamic(&out,src,st2,(int[]){0,0},2,(int[]){1,1},2,s)!=0;
    refused[4]=mlx_slice_dynamic(&out,src,st1,(int[]){0},1,(int[]){2,9},2,s)!=0;
    refused[5]=mlx_slice_dynamic(&out,src,st_f,(int[]){0},1,(int[]){1,1},2,s)!=0;
    refused[6]=mlx_slice_dynamic(&out,src,st_b,(int[]){0},1,(int[]){1,1},2,s)!=0;
    refused[7]=mlx_slice_dynamic(&out,src,st_2d,(int[]){0},1,(int[]){1,1},2,s)!=0;
    refused[8]=mlx_slice_update_dynamic(&out,src,upd,st3,(int[]){0,0,0},3,s)!=0;
    refused[9]=mlx_slice_update_dynamic(&out,src,upd,st2,(int[]){0},1,s)!=0;
    refused[10]=mlx_slice_update_dynamic(&out,src,upd,st1,(int[]){3},1,s)!=0;
    refused[11]=mlx_slice_update_dynamic(&out,src,upd,st2,(int[]){0,0},2,s)!=0;
    refused[12]=mlx_slice_update_dynamic(&out,src,upd_big1,st1,(int[]){0},1,s)!=0;
    refused[13]=mlx_slice_update_dynamic(&out,src,upd_big2,st1,(int[]){0},1,s)!=0;
    mlx_set_error_handler(report_error,NULL,NULL);
    emit_ints(r->id,refused,14);
    release(st_2d); release(st_b); release(st_f); release(st3); release(st2); release(st1);
    release(upd_big2); release(upd_big1); release(upd); release(out); release(src);
}

// moe_routes.py:26-31: put_along_axis(zeros, order, arange, axis=0) inverts the permutation order,
// the row (n a power of two; order[i] = (i*seed+7) mod n with seed odd). zeros and arange are host data.
// FORM: put_along_axis_perm seeds=1 rank=1..1 param=-
static void f_put_along_axis_perm(const row *r) {
    note_input(r,r->dt);
    int n=r->dims[0];
    assert(r->dt==MLX_UINT32 && !(n&(n-1)) && (r->seeds[0]&1));
    uint32_t *order=malloc((size_t)n*4),*count=malloc((size_t)n*4),*zero=calloc((size_t)n,4);
    for(int i=0;i<n;i++) {
        order[i]=(uint32_t)(((int64_t)i*r->seeds[0]+7)&(n-1));
        count[i]=(uint32_t)i;
    }
    mlx_array o=mlx_array_new_data(order,&n,1,MLX_UINT32),a=mlx_array_new_data(count,&n,1,MLX_UINT32);
    mlx_array z=mlx_array_new_data(zero,&n,1,MLX_UINT32);
    free(order); free(count); free(zero);
    RUN(mlx_put_along_axis(&y,z,o,a,0,s));
    release(o); release(a); release(z);
}

// Router top-8 gather: x (T,C) is the row (seeds[0]); indices (T,8) uint32 < C from seeds[1].
// FORM: take_along_axis_k8 seeds=2 rank=2..2 param=-
static void f_take_along_axis_k8(const row *r) {
    int t=r->dims[0],c=r->dims[1];
    mlx_array x=signed_in(r,0);
    uint32_t *ids=malloc((size_t)t*8*4);
    for(int i=0;i<t*8;i++) ids[i]=(uint32_t)(((int64_t)(i/8)*r->seeds[1]+(i%8)*29)%c);
    mlx_array idx=mlx_array_new_data(ids,(int[]){t,8},2,MLX_UINT32);
    free(ids);
    RUN(mlx_take_along_axis(&y,x,idx,-1,s));
    release(x); release(idx);
}

// Embedding lookup weight[ids] (quantized.py:151-160): the table (R,C) is the row; ids (1,param)
// int32 < R from seeds[1]. Integer tables hold a hash of the index, so every row differs.
static float index_hash(size_t i,int seed) { return (float)((uint32_t)(i*2654435761u+(uint32_t)seed)>>8); }

// FORM: take_rows seeds=2 rank=2..2 param=1,4,8192
static void f_take_rows(const row *r) {
    note_input(r,r->dt);
    int rows=r->dims[0];
    mlx_array table=make_with(r->dt,r->dims,r->rank,r->seeds[0],r->dt==MLX_UINT32 ? index_hash : signed_value);
    int32_t *ids=malloc((size_t)r->param*4);
    for(int i=0;i<r->param;i++) ids[i]=(int32_t)(((int64_t)i*r->seeds[1]+3)%rows);
    mlx_array idx=mlx_array_new_data(ids,(int[]){1,r->param},2,MLX_INT32);
    free(ids);
    RUN(mlx_take_axis(&y,table,idx,0,s));
    release(table); release(idx);
}

static mlx_array ints(mlx_dtype dt,const int64_t *v,const int *dims,int rank) {
    size_t n=1;
    for(int i=0;i<rank;i++) n*=dims[i];
    unsigned char *data=malloc(n*8+1);
    for(size_t i=0;i<n;i++) switch(dt){
        case MLX_INT8: ((int8_t*)data)[i]=(int8_t)v[i]; break;
        case MLX_UINT8: ((uint8_t*)data)[i]=(uint8_t)v[i]; break;
        case MLX_INT16: ((int16_t*)data)[i]=(int16_t)v[i]; break;
        case MLX_UINT16: ((uint16_t*)data)[i]=(uint16_t)v[i]; break;
        case MLX_INT32: ((int32_t*)data)[i]=(int32_t)v[i]; break;
        case MLX_UINT32: ((uint32_t*)data)[i]=(uint32_t)v[i]; break;
        case MLX_INT64: ((int64_t*)data)[i]=v[i]; break;
        case MLX_UINT64: ((uint64_t*)data)[i]=(uint64_t)v[i]; break;
        case MLX_BOOL: ((bool*)data)[i]=v[i]!=0; break;
        case MLX_FLOAT32: ((float*)data)[i]=(float)v[i]; break;
        default: exit(3);
    }
    mlx_array a=mlx_array_new_data(data,dims,rank,dt);
    free(data);
    return a;
}

// Cases 0-1 are a[idx] as the binding calls it: axis 0, whole rows.
// FORM: gather seeds=1 rank=2..3 param=0..16
static void f_gather(const row *r) {
    mlx_array a=in(r,0);
    const int *d=r->dims;
    mlx_array ix[3];
    int n=0,axes[3]={0,0,0},slice[3];
    switch(r->param){
        case 0: ix[n++]=ints(MLX_INT32,(int64_t[]){3,-1,0,d[0]-2,1,-d[0]},(int[]){2,3},2);
                slice[0]=1; slice[1]=d[1]; break;
        case 1: ix[n++]=ints(MLX_UINT8,(int64_t[]){3,0,1,2},(int[]){4},1);
                slice[0]=1; slice[1]=d[1]; break;
        case 2: ix[n++]=ints(MLX_INT32,(int64_t[]){0,-1,2},(int[]){3,1},2);
                ix[n++]=ints(MLX_INT32,(int64_t[]){4,-2},(int[]){1,2},2);
                axes[1]=2; slice[0]=1; slice[1]=d[1]; slice[2]=1; break;
        case 3: ix[n++]=ints(MLX_INT32,(int64_t[]){1,-1,0,3},(int[]){4},1);
                axes[0]=1; slice[0]=2; slice[1]=1; slice[2]=3; break;
        case 4: slice[0]=2; slice[1]=3; slice[2]=4; break;
        case 5: ix[n++]=ints(MLX_INT64,(int64_t[]){-1,-d[1],2,0},(int[]){2,2},2);
                axes[0]=1; slice[0]=d[0]; slice[1]=1; slice[2]=d[2]; break;
        case 6: ix[n++]=ints(MLX_INT32,(int64_t[]){0,-2,3,-d[0]},(int[]){2,2},2);
                slice[0]=2; slice[1]=d[1]; break;
        case 7: ix[n++]=ints(MLX_INT8,(int64_t[]){-1,-d[0],0,2},(int[]){2,2},2);
                slice[0]=1; slice[1]=d[1]; break;
        case 8: ix[n++]=ints(MLX_INT16,(int64_t[]){-1,-d[0],0,2},(int[]){2,2},2);
                slice[0]=1; slice[1]=d[1]; break;
        case 9: ix[n++]=ints(MLX_INT8,(int64_t[]){-1,-d[1],2,0},(int[]){2,2},2);
                axes[0]=1; slice[0]=d[0]; slice[1]=1; slice[2]=d[2]; break;
        case 10: ix[n++]=ints(MLX_INT16,(int64_t[]){-1,-d[1],2,0},(int[]){2,2},2);
                 axes[0]=1; slice[0]=d[0]; slice[1]=1; slice[2]=d[2]; break;
        // One element per index triple; the second index broadcasts.
        case 11: ix[n++]=ints(MLX_INT64,(int64_t[]){0,1,2,-1,1,0},(int[]){2,3},2);
                 ix[n++]=ints(MLX_UINT32,(int64_t[]){5,0,2},(int[]){1,3},2);
                 ix[n++]=ints(MLX_INT64,(int64_t[]){-1,4,0,1,-2,3},(int[]){2,3},2);
                 axes[1]=1; axes[2]=2; slice[0]=slice[1]=slice[2]=1; break;
        // Neither the array nor the index is row contiguous.
        case 12: { mlx_array t=mlx_array_new(),u=mlx_array_new(),raw=ints(MLX_INT32,(int64_t[]){0,1,2,-1,3,-2},(int[]){2,3},2);
                 OK(mlx_transpose_axes(&t,a,(int[]){2,0,1},3,s)); release(a); a=t;
                 OK(mlx_transpose_axes(&u,raw,(int[]){1,0},2,s)); release(raw); ix[n++]=u;
                 slice[0]=1; slice[1]=2; slice[2]=3; break; }
        // Three rank-3 unsigned index arrays mixing uint64, uint32 (with broadcast) and uint16.
        case 13: ix[n++]=ints(MLX_UINT64,(int64_t[]){0,1,2,3,1,0},(int[]){1,2,3},3);
                 ix[n++]=ints(MLX_UINT32,(int64_t[]){5,0,2},(int[]){1,1,3},3);
                 ix[n++]=ints(MLX_UINT16,(int64_t[]){4,0,2,1,3,2},(int[]){1,2,3},3);
                 axes[1]=1; axes[2]=2; slice[0]=slice[1]=slice[2]=1; break;
        // Reversed (negative-stride) source [d0-1, d1-1, d2-1] and reversed index view [3].
        case 14: { mlx_array ra=mlx_array_new(),ri=mlx_array_new(),raw=ints(MLX_INT32,(int64_t[]){0,1,-1,2},(int[]){4},1);
                 OK(mlx_slice(&ra,a,(int[]){d[0]-1,d[1]-1,d[2]-1},3,(int[]){0,0,0},3,(int[]){-1,-1,-1},3,s)); release(a); a=ra;
                 OK(mlx_slice(&ri,raw,(int[]){3},1,(int[]){0},1,(int[]){-1},1,s)); release(raw); ix[n++]=ri;
                 axes[0]=1; slice[0]=2; slice[1]=1; slice[2]=3; break; }
        // Narrow signed/unsigned indices (int8, int16, uint8) with negative in-range values.
        case 15: ix[n++]=ints(MLX_INT8,(int64_t[]){-1,0,-d[0],2},(int[]){2,2},2);
                 ix[n++]=ints(MLX_INT16,(int64_t[]){-2,3,-d[1],1},(int[]){2,2},2);
                 ix[n++]=ints(MLX_UINT8,(int64_t[]){4,0,2,1},(int[]){2,2},2);
                 axes[1]=1; axes[2]=2; slice[0]=slice[1]=slice[2]=1; break;
        // Scalar (0-d) index array on axis 1.
        case 16: ix[n++]=ints(MLX_INT32,(int64_t[]){-2},(int[]){},0);
                 axes[0]=1; slice[0]=2; slice[1]=1; slice[2]=3; break;
    }
    mlx_vector_array v=mlx_vector_array_new_data(ix,n);
    RUN(mlx_gather(&y,a,v,axes,n,slice,r->rank,s));
    OK(mlx_vector_array_free(v));
    for(int i=0;i<n;i++) release(ix[i]);
    release(a);
}

// FORM: gather_refusals seeds=1 rank=3..3 param=-
static void f_gather_refusals(const row *r) {
    mlx_array a=in(r,0),out=mlx_array_new();
    mlx_array i1=ints(MLX_INT32,(int64_t[]){0,1},(int[]){2},1),i3=ints(MLX_INT32,(int64_t[]){0,1,0},(int[]){3},1);
    mlx_array ib=ints(MLX_BOOL,(int64_t[]){1,0},(int[]){2},1),ifl=ints(MLX_FLOAT32,(int64_t[]){0,1},(int[]){2},1);
    const int *d=r->dims;
    int whole[3]={1,d[1],d[2]},big[3]={1,d[1]+1,d[2]};
    mlx_vector_array vb=mlx_vector_array_new_data(&ib,1),vf=mlx_vector_array_new_data(&ifl,1);
    mlx_vector_array v1=mlx_vector_array_new_data(&i1,1),v2=mlx_vector_array_new_data((mlx_array[]){i1,i1},2);
    mlx_vector_array v13=mlx_vector_array_new_data((mlx_array[]){i1,i3},2);
    mlx_set_error_handler(ignore_error,NULL,NULL);
    int32_t refused[8];
    refused[0]=mlx_gather(&out,a,vb,(int[]){0},1,whole,3,s)!=0;
    refused[1]=mlx_gather(&out,a,vf,(int[]){0},1,whole,3,s)!=0;
    refused[2]=mlx_gather(&out,a,v2,(int[]){1,1},2,(int[]){1,1,d[2]},3,s)!=0;
    refused[3]=mlx_gather(&out,a,v1,(int[]){-3},1,whole,3,s)!=0;
    refused[4]=mlx_gather(&out,a,v2,(int[]){0},1,whole,3,s)!=0;
    refused[5]=mlx_gather(&out,a,v1,(int[]){0},1,big,3,s)!=0;
    refused[6]=mlx_gather(&out,a,v1,(int[]){0},1,whole,2,s)!=0;
    refused[7]=mlx_gather(&out,a,v13,(int[]){0,1},2,(int[]){1,1,d[2]},3,s)!=0;
    mlx_set_error_handler(report_error,NULL,NULL);
    emit_ints(r->id,refused,8);
    OK(mlx_vector_array_free(vb)); OK(mlx_vector_array_free(vf)); OK(mlx_vector_array_free(v1));
    OK(mlx_vector_array_free(v2)); OK(mlx_vector_array_free(v13));
    release(i1); release(i3); release(ib); release(ifl); release(out); release(a);
}

// Stock MLX v0.33.0 indexing parity form (#1369): exercises gather_front (wpt=1/2), gather
// (incl. 4-index JIT tail), take/take_axis, gather_axis (cc/ncnc + broadcast), scatter_axis
// (none/sum + nc + broadcast), scatter (none/add/max/min/prod + nidx=0,1,2,3 + nwork=1,4),
// and masked_scatter (full/prefix mask, non-contiguous src, broadcast value, OOB true count).
// FORM: stock_indexing_1369 seeds=2 rank=1..4 param=0..15
static void f_stock_indexing_1369(const row *r) {
    const int *d=r->dims;
    switch(r->param) {
        case 0: { // take_axis axis=0 -> gather_front wpt=2 (sizeof<4, slice>8) / wpt=1 (sizeof>=4)
            mlx_array a=in(r,0);
            mlx_array idx=ints(MLX_INT32,(int64_t[]){0,-1,3,-d[0],2,1},(int[]){2,3},2);
            RUN(mlx_take_axis(&y,a,idx,0,s));
            release(idx); release(a);
            break;
        }
        case 1: { // take_axis axis=0 -> gather_front wpt=1 (slice_size == 8) with int64 indices
            mlx_array a=in(r,0);
            mlx_array idx=ints(MLX_INT64,(int64_t[]){-1,0,4,-d[0],2},(int[]){5},1);
            RUN(mlx_take_axis(&y,a,idx,0,s));
            release(idx); release(a);
            break;
        }
        case 2: { // take_axis axis=1 on 3D (general gather + transpose + squeeze)
            mlx_array a=in(r,0);
            mlx_array idx=ints(MLX_INT16,(int64_t[]){-1,0,2,-d[1]},(int[]){2,2},2);
            RUN(mlx_take_axis(&y,a,idx,1,s));
            release(idx); release(a);
            break;
        }
        case 3: { // take on transposed + reversed source
            mlx_array a=in(r,0), t=mlx_array_new(), rev=mlx_array_new();
            OK(mlx_transpose_axes(&t,a,(int[]){2,0,1},3,s));
            OK(mlx_slice(&rev,t,(int[]){d[2]-1,d[0]-1,d[1]-1},3,(int[]){0,0,0},3,(int[]){-1,-1,-1},3,s));
            mlx_array idx=ints(MLX_INT32,(int64_t[]){0,-1,7,-5,12,3},(int[]){2,3},2);
            RUN(mlx_take(&y,rev,idx,s));
            release(idx); release(rev); release(t); release(a);
            break;
        }
        case 4: { // take_along_axis cc with uint16 indices
            mlx_array a=in(r,0);
            mlx_array idx=ints(MLX_UINT16,(int64_t[]){
                0,2,1,3, 4,1,0,2, 3,0,4,1,
                1,3,2,0, 2,4,1,3, 0,1,3,4
            },(int[]){2,3,4},3);
            RUN(mlx_take_along_axis(&y,a,idx,1,s));
            release(idx); release(a);
            break;
        }
        case 5: { // take_along_axis ncnc (transposed src + transposed int8 idx with broadcast + negative wrap)
            mlx_array a=in(r,0), at=mlx_array_new();
            OK(mlx_transpose_axes(&at,a,(int[]){1,0,2},3,s)); // [d1, d0, d2] = [6, 4, 5]
            mlx_array raw2=ints(MLX_INT8,(int64_t[]){-1,0,2,-4, 1,-2,3,0, -3,1,0,-1, 2,-1,0,1, -2,3,1,-4},(int[]){5,4},2);
            mlx_array rt2=mlx_array_new(), idx2=mlx_array_new();
            OK(mlx_transpose_axes(&rt2,raw2,(int[]){1,0},2,s)); // [4, 5] non-contiguous
            OK(mlx_expand_dims(&idx2,rt2,0,s));                 // [1, 4, 5] broadcasts dim 0 -> 6
            RUN(mlx_take_along_axis(&y,at,idx2,1,s));
            release(idx2); release(rt2); release(raw2); release(at); release(a);
            break;
        }
        case 6: { // put_along_axis: strictly unique indices per lane (k=0,1,2 -> distinct mod 6), transposed nc upd + negative wrap
            mlx_array a=in(r,0); // [4, 6, 5]
            int8_t idx_vals[4*3*5];
            for(int o=0;o<4;o++) for(int k=0;k<3;k++) for(int inn=0;inn<5;inn++) {
                int v=(k*2+o+inn)%6;
                idx_vals[(o*3+k)*5+inn]=(int8_t)((k==1)?(v-6):v);
            }
            mlx_array idx=mlx_array_new_data(idx_vals,(int[]){4,3,5},3,MLX_INT8);
            mlx_array u0=make(r->dt,(int[]){5,3,4},3,r->seeds[1]), ut=mlx_array_new();
            OK(mlx_transpose_axes(&ut,u0,(int[]){2,1,0},3,s)); // [4, 3, 5] non-contiguous
            RUN(mlx_put_along_axis(&y,a,idx,ut,1,s));
            release(ut); release(u0); release(idx); release(a);
            break;
        }
        case 7: { // scatter_add_axis: unique indices per lane + scalar/broadcast upd + non-contiguous idx
            mlx_array a=in(r,0); // [4, 6, 5]
            mlx_array raw=ints(MLX_INT16,(int64_t[]){
                0,-1,2, 1,-2,3, 2,-3,4, 3,-4,5, 4,-5,0
            },(int[]){5,3},2);
            mlx_array it=mlx_array_new(), idx=mlx_array_new();
            OK(mlx_transpose_axes(&it,raw,(int[]){1,0},2,s)); // [3, 5] non-contiguous
            OK(mlx_expand_dims(&idx,it,0,s));                 // [1, 3, 5] broadcasts dim 0 -> 4
            mlx_array upd=make(r->dt,(int[]){4,3,5},3,r->seeds[1]);
            RUN(mlx_scatter_add_axis(&y,a,idx,upd,1,s));
            release(upd); release(idx); release(it); release(raw); release(a);
            break;
        }
        case 8: { // mlx_scatter (None), nidx=1, updc=true, unique indices + negative wrap
            mlx_array a=in(r,0); // [6, 5]
            mlx_array i0=ints(MLX_INT32,(int64_t[]){0,-1,3,1},(int[]){4},1);
            mlx_array upd=make(r->dt,(int[]){4,1,5},3,r->seeds[1]);
            mlx_vector_array v=mlx_vector_array_new_data(&i0,1);
            RUN(mlx_scatter(&y,a,v,upd,(int[]){0},1,s));
            OK(mlx_vector_array_free(v));
            release(upd); release(i0); release(a);
            break;
        }
        case 9: { // mlx_scatter_add (Sum), nidx=2 (int32 + uint16 broadcast), updc=false (transposed upd)
            mlx_array a=in(r,0); // [4, 6, 5]
            mlx_array i0=ints(MLX_INT32,(int64_t[]){0,-1,2},(int[]){3,1},2);
            mlx_array i1=ints(MLX_UINT16,(int64_t[]){1,4},(int[]){1,2},2);
            mlx_array u0=make(r->dt,(int[]){5,2,3},3,r->seeds[1]), ut=mlx_array_new(), upd=mlx_array_new();
            OK(mlx_transpose_axes(&ut,u0,(int[]){2,1,0},3,s)); // [3, 2, 5] non-contiguous
            OK(mlx_reshape(&upd,ut,(int[]){3,2,1,1,5},5,s));   // non-contiguous [3, 2, 1, 1, 5]
            mlx_vector_array v=mlx_vector_array_new_data((mlx_array[]){i0,i1},2);
            RUN(mlx_scatter_add(&y,a,v,upd,(int[]){0,1},2,s));
            OK(mlx_vector_array_free(v));
            release(upd); release(ut); release(u0); release(i1); release(i0); release(a);
            break;
        }
        case 10: { // mlx_scatter_max (Max), nidx=1, idx_ndim=2 with idx_to_out=2 -> nwork=4, updc=true
            mlx_array a=in(r,0); // [4, 5] (size=20)
            int32_t ids[40];
            for(int k=0;k<40;k++) ids[k]=(k*3+1)%4;
            mlx_array i0=mlx_array_new_data(ids,(int[]){4,10},2,MLX_INT32); // idx_size=40 -> idx_to_out=2 -> nwork=4
            mlx_array upd=make(r->dt,(int[]){4,10,1,5},4,r->seeds[1]);
            mlx_vector_array v=mlx_vector_array_new_data(&i0,1);
            RUN(mlx_scatter_max(&y,a,v,upd,(int[]){0},1,s));
            OK(mlx_vector_array_free(v));
            release(upd); release(i0); release(a);
            break;
        }
        case 11: { // mlx_scatter_min (Min), nidx=1, idx_ndim=2 (nwork=4), updc=false
            mlx_array a=in(r,0); // [4, 5]
            int32_t ids[40];
            for(int k=0;k<40;k++) ids[k]=((k*5+2)%4)-((k%3==0)?4:0); // mix positive and negative
            mlx_array i0=mlx_array_new_data(ids,(int[]){4,10},2,MLX_INT32);
            mlx_array u0=make(r->dt,(int[]){5,10,4},3,r->seeds[1]), ut=mlx_array_new(), upd=mlx_array_new();
            OK(mlx_transpose_axes(&ut,u0,(int[]){2,1,0},3,s)); // [4, 10, 5] non-contiguous
            OK(mlx_expand_dims(&upd,ut,2,s));                  // [4, 10, 1, 5] non-contiguous
            mlx_vector_array v=mlx_vector_array_new_data(&i0,1);
            RUN(mlx_scatter_min(&y,a,v,upd,(int[]){0},1,s));
            OK(mlx_vector_array_free(v));
            release(upd); release(ut); release(u0); release(i0); release(a);
            break;
        }
        case 12: { // mlx_scatter_prod (Prod), nidx=1 with int64 indices, unique destinations
            mlx_array a=in(r,0); // [6, 5]
            mlx_array i0=ints(MLX_INT64,(int64_t[]){1,-1,4,0},(int[]){4},1);
            mlx_array upd=make(r->dt,(int[]){4,1,5},3,r->seeds[1]);
            mlx_vector_array v=mlx_vector_array_new_data(&i0,1);
            RUN(mlx_scatter_prod(&y,a,v,upd,(int[]){0},1,s));
            OK(mlx_vector_array_free(v));
            release(upd); release(i0); release(a);
            break;
        }
        case 13: { // mlx_masked_scatter: full-rank mask + non-contiguous strided src + extra true positions beyond src
            mlx_array a=in(r,0); // [4, 5]
            mlx_array mask=ints(MLX_BOOL,(int64_t[]){
                1,0,1,0,1,
                0,1,1,0,0,
                1,1,0,1,0,
                0,1,0,1,1
            },(int[]){4,5},2); // 11 trues; src has only 8 elements -> last 3 trues keep a's values
            mlx_array s1=make(r->dt,(int[]){16},1,r->seeds[1]), src_nc=mlx_array_new();
            OK(mlx_slice(&src_nc,s1,(int[]){0},1,(int[]){16},1,(int[]){2},1,s)); // [8] stride 2 -> non-contiguous!
            RUN(mlx_masked_scatter(&y,a,mask,src_nc,s));
            release(src_nc); release(s1); release(mask); release(a);
            break;
        }
        case 14: { // mlx_masked_scatter: prefix mask [4] on [4, 5] + broadcast value [3, 1] -> [3, 5]
            mlx_array a=in(r,0); // [4, 5]
            mlx_array mask=ints(MLX_BOOL,(int64_t[]){1,0,1,1},(int[]){4},1);
            mlx_array src=make(r->dt,(int[]){3,1},2,r->seeds[1]);
            RUN(mlx_masked_scatter(&y,a,mask,src,s));
            release(src); release(mask); release(a);
            break;
        }
        case 15: { // Counted JIT tail: 4-index gather (nidx=4) on [2, 3, 2, 3]
            mlx_array a=in(r,0);
            mlx_array i0=ints(MLX_INT32,(int64_t[]){0,-1,1},(int[]){3},1);
            mlx_array i1=ints(MLX_INT32,(int64_t[]){2,0,-1},(int[]){3},1);
            mlx_array i2=ints(MLX_INT32,(int64_t[]){1,0,1},(int[]){3},1);
            mlx_array i3=ints(MLX_INT32,(int64_t[]){-1,1,0},(int[]){3},1);
            mlx_vector_array v=mlx_vector_array_new_data((mlx_array[]){i0,i1,i2,i3},4);
            RUN(mlx_gather(&y,a,v,(int[]){0,1,2,3},4,(int[]){1,1,1,1},4,s));
            OK(mlx_vector_array_free(v));
            release(i3); release(i2); release(i1); release(i0); release(a);
            break;
        }
    }
}

// FORM: stock_indexing_refusals seeds=1 rank=2..3 param=-
static void f_stock_indexing_refusals(const row *r) {
    mlx_array a=in(r,0), out=mlx_array_new(); // [4, 5] float32
    mlx_array a64=make(MLX_INT64,(int[]){4,5},2,r->seeds[0]);
    mlx_array u64=make(MLX_UINT64,(int[]){4,5},2,r->seeds[0]);
    mlx_array idx2=ints(MLX_INT32,(int64_t[]){0,1,2,3, 1,2,3,0},(int[]){4,2},2);
    mlx_array upd2=make(MLX_FLOAT32,(int[]){4,2},2,11);
    mlx_array upd64=make(MLX_INT64,(int[]){4,2},2,11);
    mlx_array i1=ints(MLX_INT32,(int64_t[]){0,1},(int[]){2},1);
    mlx_array ib=ints(MLX_BOOL,(int64_t[]){1,0},(int[]){2},1);
    mlx_array ifl=make(MLX_FLOAT32,(int[]){2},1,7);
    mlx_array su=make(MLX_FLOAT32,(int[]){2,1,5},3,13);
    mlx_array su64=make(MLX_INT64,(int[]){2,1,5},3,13);
    mlx_array bad_su=make(MLX_FLOAT32,(int[]){2,2,6},3,13);
    mlx_array m_bad_dt=ints(MLX_INT32,(int64_t[]){1,0,1,0},(int[]){4},1);
    mlx_array m_bad_sh=ints(MLX_BOOL,(int64_t[]){1,0,1},(int[]){3},1);
    mlx_array m_ok=ints(MLX_BOOL,(int64_t[]){1,0,1,0},(int[]){4},1);
    mlx_array v_bad_nd=make(MLX_FLOAT32,(int[]){2,2,5},3,17);
    mlx_vector_array v1=mlx_vector_array_new_data(&i1,1);
    mlx_vector_array vb=mlx_vector_array_new_data(&ib,1);
    mlx_vector_array vf=mlx_vector_array_new_data(&ifl,1);
    mlx_vector_array v2=mlx_vector_array_new_data((mlx_array[]){i1,i1},2);

    mlx_set_error_handler(ignore_error,NULL,NULL);
    int32_t refused[12];
    refused[0]=(mlx_put_along_axis(&out,a64,idx2,upd64,1,s)!=0 || mlx_array_eval(out)!=0);
    refused[1]=(mlx_scatter_add_axis(&out,u64,idx2,upd64,1,s)!=0 || mlx_array_eval(out)!=0);
    refused[2]=(mlx_scatter(&out,a64,v1,su64,(int[]){0},1,s)!=0 || mlx_array_eval(out)!=0);
    refused[3]=(mlx_scatter_add(&out,u64,v1,su64,(int[]){0},1,s)!=0 || mlx_array_eval(out)!=0);
    // Note: stock ops.cpp:4138 throws raw `const char*` on bool scatter indices (uncaught by mlx-c);
    // test mismatched axes/indices count instead here.
    refused[4]=mlx_scatter(&out,a,v2,su,(int[]){0},1,s)!=0;
    refused[5]=mlx_scatter(&out,a,vf,su,(int[]){0},1,s)!=0;
    refused[6]=mlx_scatter(&out,a,v2,su,(int[]){0,0},2,s)!=0;
    refused[7]=mlx_scatter(&out,a,v1,bad_su,(int[]){0},1,s)!=0;
    refused[8]=mlx_take_along_axis(&out,a,i1,1,s)!=0;
    refused[9]=mlx_masked_scatter(&out,a,m_bad_dt,upd2,s)!=0;
    refused[10]=mlx_masked_scatter(&out,a,m_bad_sh,upd2,s)!=0;
    refused[11]=mlx_masked_scatter(&out,a,m_ok,v_bad_nd,s)!=0;
    mlx_set_error_handler(report_error,NULL,NULL);
    emit_ints(r->id,refused,12);

    OK(mlx_vector_array_free(v2)); OK(mlx_vector_array_free(vf)); OK(mlx_vector_array_free(vb)); OK(mlx_vector_array_free(v1));
    release(v_bad_nd); release(m_ok); release(m_bad_sh); release(m_bad_dt); release(bad_su); release(su64); release(su);
    release(ifl); release(ib); release(i1); release(upd64); release(upd2); release(idx2); release(u64); release(a64);
    release(out); release(a);
}

// param = op*6 + mode (op: 0=add,1=max,2=min,3=prod; mode: 0=pos stride, 1=neg stride,
// 2=scalar bcast, 3=1D row bcast, 4=mixed dtype cast, 5=empty slice).
// FORM: slice_update_op seeds=2 rank=2..2 param=0..23
static void f_slice_update_op(const row *r) {
    int op=r->param/6, mode=r->param%6;
    mlx_array src=signed_in(r,0);
    int st[2], sp[2], sd[2];
    mlx_array upd;
    if(mode==0){
        st[0]=1; st[1]=1; sp[0]=5; sp[1]=7; sd[0]=2; sd[1]=2;
        upd=make_with(r->dt,(int[]){2,3},2,r->seeds[1],signed_value);
    }else if(mode==1){
        st[0]=5; st[1]=6; sp[0]=0; sp[1]=0; sd[0]=-2; sd[1]=-2;
        upd=make_with(r->dt,(int[]){3,3},2,r->seeds[1],signed_value);
    }else if(mode==2){
        st[0]=0; st[1]=1; sp[0]=6; sp[1]=7; sd[0]=2; sd[1]=3;
        upd=make_with(r->dt,(int[]){1},0,r->seeds[1],signed_value);
    }else if(mode==3){
        st[0]=1; st[1]=0; sp[0]=5; sp[1]=6; sd[0]=1; sd[1]=2;
        upd=make_with(r->dt,(int[]){3},1,r->seeds[1],signed_value);
    }else if(mode==4){
        st[0]=0; st[1]=0; sp[0]=4; sp[1]=5; sd[0]=2; sd[1]=2;
        if(r->dt==MLX_INT32){
            // Use values whose pre-cast vs post-cast results differ (e.g. 2 + int(-0.75)=2 vs int(1.25)=1,
            // and 2 * int(1.5)=2 vs int(3.0)=3).
            release(src);
            int32_t sv[48];
            for(int i=0;i<48;i++) sv[i]=(i%2==0)?(2+(i%5)):(-(2+(i%4)));
            src=mlx_array_new_data(sv,r->dims,r->rank,MLX_INT32);
            static const float uv[6]={-0.75f,1.5f,-1.75f,0.75f,2.5f,-0.5f};
            upd=mlx_array_new_data(uv,(int[]){2,3},2,MLX_FLOAT32);
        }else{
            upd=make_with(MLX_INT32,(int[]){2,3},2,r->seeds[1],signed_value);
        }
    }else{
        st[0]=2; st[1]=1; sp[0]=2; sp[1]=5; sd[0]=1; sd[1]=1;
        upd=make_with(r->dt,(int[]){0,4},2,r->seeds[1],signed_value);
    }
    RUN(call_slice_update_op(op,&y,src,upd,st,2,sp,2,sd,2));
    release(upd); release(src);
}

// FORM: slice_update_neg seeds=2 rank=2..2 param=0,1
static void f_slice_update_neg(const row *r) {
    mlx_array src=signed_in(r,0);
    if(r->param==0){
        mlx_array upd=make_with(r->dt,(int[]){3,3},2,r->seeds[1],signed_value);
        RUN(mlx_slice_update(&y,src,upd,(int[]){5,6},2,(int[]){0,0},2,(int[]){-2,-2},2,s));
        release(upd);
    }else{
        mlx_array upd=make_with(r->dt,(int[]){4},1,r->seeds[1],signed_value);
        RUN(mlx_slice_update(&y,src,upd,(int[]){1,7},2,(int[]){5,0},2,(int[]){2,-2},2,s));
        release(upd);
    }
    release(src);
}

// param: op (0=add,1=max,2=min,3=prod) + 4 for an array update instead of a scalar. The source is a transposed view, half
// of its last axis is updated: the scaled long-context RoPE (`x.at[..., :dim].multiply(scale)`).
// FORM: slice_update_op_tr seeds=2 rank=4..4 param=0..7
static void f_slice_update_op_tr(const row *r) {
    mlx_array x=signed_in(r,0),src=mlx_array_new(),upd;
    OK(mlx_transpose_axes(&src,x,(int[]){0,2,1,3},4,s));
    int half=r->dims[3]/2, ud[4]={r->dims[0],r->dims[2],r->dims[1],half};
    upd=make_with(r->dt,ud,r->param<4?0:4,r->seeds[1],signed_value);
    RUN(call_slice_update_op(r->param%4,&y,src,upd,(int[]){0,0,0,0},4,ud,4,(int[]){1,1,1,1},4));
    release(upd); release(src); release(x);
}

// #1369 part2 #9: src [2,1,3,8], update [1,1,1,4], stop {2,1,3,4}.
// param: 0=add, 1=max, 2=min, 3=prod, 4=plain slice_update.
// FORM: slice_update_unit_bcast seeds=2 rank=4..4 param=0..4
static void f_slice_update_unit_bcast(const row *r) {
    mlx_array src=signed_in(r,0);
    mlx_array upd=make_with(r->dt,(int[]){1,1,1,4},4,r->seeds[1],signed_value);
    int st[4]={0,0,0,0}, sp[4]={2,1,3,4}, sd[4]={1,1,1,1};
    if(r->param==4) RUN(mlx_slice_update(&y,src,upd,st,4,sp,4,sd,4,s));
    else RUN(call_slice_update_op(r->param,&y,src,upd,st,4,sp,4,sd,4));
    release(upd); release(src);
}

// FORM: slice_update_op_special seeds=0 rank=2..2 param=0..3
static void f_slice_update_op_special(const row *r) {
    static const float svals[8]={-0.0f, 0.0f, NAN, 1.5f, -2.0f, INFINITY, -0.0f, 3.0f};
    static const float uvals[4]={0.0f, -0.0f, 2.0f, NAN};
    note_input(r,r->dt);
    unsigned char sd[8*4], ud[4*4];
    for(int i=0;i<8;i++){
        float v=svals[i];
        if(r->dt==MLX_FLOAT32) ((float*)sd)[i]=v;
        else if(r->dt==MLX_FLOAT16) ((_Float16*)sd)[i]=(_Float16)v;
        else ((uint16_t*)sd)[i]=bf16_bits(v);
    }
    for(int i=0;i<4;i++){
        float v=uvals[i];
        if(r->dt==MLX_FLOAT32) ((float*)ud)[i]=v;
        else if(r->dt==MLX_FLOAT16) ((_Float16*)ud)[i]=(_Float16)v;
        else ((uint16_t*)ud)[i]=bf16_bits(v);
    }
    mlx_array src=mlx_array_new_data(sd,(int[]){2,4},2,r->dt);
    mlx_array upd=mlx_array_new_data(ud,(int[]){2,2},2,r->dt);
    RUN(call_slice_update_op(r->param,&y,src,upd,(int[]){0,0},2,(int[]){2,4},2,(int[]){1,2},2));
    release(upd); release(src);
}

// param: 0=partial max, 1=partial min, 2=full-pos max, 3=full-pos min.
// Tests -NaN and payload NaN in both src and update to verify partial slices canonicalize
// NaN (matching SliceUpdate Max/Min) while full positive-stride slices preserve input NaN bits.
// FORM: slice_update_op_nan_bits seeds=0 rank=2..2 param=0..3
static void f_slice_update_op_nan_bits(const row *r) {
    note_input(r,r->dt);
    const float nnan=order_val_at(7), pnan=order_val_at(8);
    const float svals[8]={nnan, 1.5f, pnan, -2.0f, 3.0f, nnan, -1.0f, pnan};
    const float uvals_part[4]={2.0f, -0.5f, nnan, pnan};
    const float uvals_full[8]={2.0f, nnan, -0.5f, pnan, nnan, 1.0f, pnan, 0.5f};
    int op=(r->param&1)==0?1:2;
    bool full=(r->param>=2);
    mlx_array src=make_float_bits(r->dt,(int[]){2,4},2,svals,8);
    if(full){
        mlx_array upd=make_float_bits(r->dt,(int[]){2,4},2,uvals_full,8);
        RUN(call_slice_update_op(op,&y,src,upd,(int[]){0,0},2,(int[]){2,4},2,(int[]){1,1},2));
        release(upd);
    }else{
        mlx_array upd=make_float_bits(r->dt,(int[]){2,2},2,uvals_part,4);
        RUN(call_slice_update_op(op,&y,src,upd,(int[]){0,0},2,(int[]){2,4},2,(int[]){1,2},2));
        release(upd);
    }
    release(src);
}

// FORM: slice_update_op_refusals seeds=2 rank=2..2 param=-
static void f_slice_update_op_refusals(const row *r) {
    mlx_array src=in(r,0), out=mlx_array_new();
    mlx_array big=make(r->dt,(int[]){4,4},2,r->seeds[1]);
    mlx_array ok=make(r->dt,(int[]){2,2},2,r->seeds[1]);
    mlx_array extra_dim=make(r->dt,(int[]){1,2,2},3,r->seeds[1]);
    mlx_set_error_handler(ignore_error,NULL,NULL);
    int32_t refused[12];
    // Oversized update that cannot broadcast into (2,2) slice:
    refused[0]=mlx_slice_update_add(&out,src,big,(int[]){0,0},2,(int[]){2,2},2,(int[]){1,1},2,s)!=0;
    refused[1]=mlx_slice_update_max(&out,src,big,(int[]){0,0},2,(int[]){2,2},2,(int[]){1,1},2,s)!=0;
    refused[2]=mlx_slice_update_min(&out,src,big,(int[]){0,0},2,(int[]){2,2},2,(int[]){1,1},2,s)!=0;
    refused[3]=mlx_slice_update_prod(&out,src,big,(int[]){0,0},2,(int[]){2,2},2,(int[]){1,1},2,s)!=0;
    // Zero stride:
    refused[4]=mlx_slice_update_add(&out,src,ok,(int[]){0,0},2,(int[]){2,2},2,(int[]){0,1},2,s)!=0;
    refused[5]=mlx_slice_update_max(&out,src,ok,(int[]){0,0},2,(int[]){2,2},2,(int[]){1,0},2,s)!=0;
    // Wrong start/stop length:
    refused[6]=mlx_slice_update_min(&out,src,ok,(int[]){0},1,(int[]){2,2},2,(int[]){1,1},2,s)!=0;
    refused[7]=mlx_slice_update_prod(&out,src,ok,(int[]){0,0},2,(int[]){2},1,(int[]){1,1},2,s)!=0;
    // Update with more dims than slice (leading size-1 dim): stock refuses via broadcast_to:
    refused[8]=mlx_slice_update_add(&out,src,extra_dim,(int[]){0,0},2,(int[]){2,2},2,(int[]){1,1},2,s)!=0;
    refused[9]=mlx_slice_update_max(&out,src,extra_dim,(int[]){0,0},2,(int[]){2,2},2,(int[]){1,1},2,s)!=0;
    refused[10]=mlx_slice_update_min(&out,src,extra_dim,(int[]){0,0},2,(int[]){2,2},2,(int[]){1,1},2,s)!=0;
    refused[11]=mlx_slice_update_prod(&out,src,extra_dim,(int[]){0,0},2,(int[]){2,2},2,(int[]){1,1},2,s)!=0;
    mlx_set_error_handler(report_error,NULL,NULL);
    emit_ints(r->id,refused,12);
    release(extra_dim); release(big); release(ok); release(out); release(src);
}

// FORM: slice_update_refusals seeds=2 rank=2..2 param=-
static void f_slice_update_refusals(const row *r) {
    mlx_array src=in(r,0), out=mlx_array_new();
    mlx_array big=make(r->dt,(int[]){4,4},2,r->seeds[1]);
    mlx_array extra1=make(r->dt,(int[]){1,2,2},3,r->seeds[1]);
    mlx_array extra5=make(r->dt,(int[]){5,2,2},3,r->seeds[1]);
    mlx_array don1=in(r,0);
    mlx_array don2=in(r,0);
    mlx_array don3=in(r,0);
    mlx_set_error_handler(ignore_error,NULL,NULL);
    int32_t refused[8];
    // Non-donated: update with more dims than src (leading size-1 or >1 dim) must refuse (#1378):
    refused[0]=mlx_slice_update(&out,src,extra1,(int[]){0,0},2,(int[]){2,2},2,(int[]){1,1},2,s)!=0;
    refused[1]=mlx_slice_update(&out,src,extra5,(int[]){0,0},2,(int[]){2,2},2,(int[]){1,1},2,s)!=0;
    // Empty slice (0,4) / (0,2): non-broadcastable or higher-rank update must still refuse:
    refused[2]=mlx_slice_update(&out,src,big,(int[]){2,0},2,(int[]){2,4},2,(int[]){1,1},2,s)!=0;
    refused[3]=mlx_slice_update(&out,src,extra1,(int[]){2,0},2,(int[]){2,2},2,(int[]){1,1},2,s)!=0;
    // Donated path (res == src): higher-rank and empty-slice non-broadcastable must refuse:
    refused[4]=mlx_slice_update(&don1,don1,extra1,(int[]){0,0},2,(int[]){2,2},2,(int[]){1,1},2,s)!=0;
    refused[5]=mlx_slice_update(&don2,don2,big,(int[]){2,0},2,(int[]){2,4},2,(int[]){1,1},2,s)!=0;
    refused[6]=mlx_slice_update(&don3,don3,extra5,(int[]){0,0},2,(int[]){2,2},2,(int[]){1,1},2,s)!=0;
    // Negative stride with higher-rank update into (2,2) slice:
    refused[7]=mlx_slice_update(&out,src,extra1,(int[]){5,6},2,(int[]){1,2},2,(int[]){-2,-2},2,s)!=0;
    mlx_set_error_handler(report_error,NULL,NULL);
    emit_ints(r->id,refused,8);
    release(don3); release(don2); release(don1); release(extra5); release(extra1); release(big); release(out); release(src);
}

// 0-d mlx_slice_update matches Stock ops.cpp:910-913 (broadcast_to(astype(update), {})):
// param 0 = same dtype, 1 = cast int32 -> float32, 2 = refusals (1-d update, non-zero slice len).
// FORM: slice_update_0d seeds=0 rank=0..0 param=0..2
static void f_slice_update_0d(const row *r) {
    mlx_array src=mlx_array_new_float(1.5f);
    if(r->param==0) {
        mlx_array upd=mlx_array_new_float(-2.25f);
        RUN(mlx_slice_update(&y,src,upd,NULL,0,NULL,0,NULL,0,s));
        release(upd);
    } else if(r->param==1) {
        mlx_array upd=mlx_array_new_int(7);
        RUN(mlx_slice_update(&y,src,upd,NULL,0,NULL,0,NULL,0,s));
        release(upd);
    } else {
        static const float one[1]={7.0f};
        mlx_array upd1=mlx_array_new_data(one,(int[]){1},1,MLX_FLOAT32);
        mlx_array upd0=mlx_array_new_float(2.0f);
        mlx_array out=mlx_array_new();
        mlx_set_error_handler(ignore_error,NULL,NULL);
        int32_t refused[2];
        refused[0]=mlx_slice_update(&out,src,upd1,NULL,0,NULL,0,NULL,0,s)!=0;
        refused[1]=mlx_slice_update(&out,src,upd0,(int[]){0},1,(int[]){1},1,(int[]){1},1,s)!=0;
        mlx_set_error_handler(report_error,NULL,NULL);
        emit_ints(r->id,refused,2);
        release(out); release(upd0); release(upd1);
    }
    release(src);
}

// mlx_take_along_axis with bool and float16/bfloat16/float32 index dtypes (#1468): param 0..3.
// FORM: taa_nonint_1468 seeds=1 rank=2..2 param=0..3
static void f_taa_nonint_1468(const row *r) {
    int p=r->param;
    mlx_array a=in(r,0);
    if(p==0) {
        static const unsigned char bm[3]={1,0,1};
        mlx_array idx=mlx_array_new_data(bm,(int[]){1,3},2,MLX_BOOL);
        RUN(mlx_take_along_axis(&y,a,idx,0,s));
        release(idx);
    } else {
        static const float fv[6]={0.0f, 1.7f, -1.0f, 2.0f, 0.2f, 1.0f};
        mlx_array idx_f=mlx_array_new_data(fv,(int[]){2,3},2,MLX_FLOAT32);
        mlx_array idx=mlx_array_new();
        mlx_dtype idt=(p==1)?MLX_FLOAT32:(p==2?MLX_FLOAT16:MLX_BFLOAT16);
        OK(mlx_astype(&idx,idx_f,idt,s));
        RUN(mlx_take_along_axis(&y,a,idx,0,s));
        release(idx); release(idx_f);
    }
    release(a);
}

// #1533: slice_update write-target / donation owner:
// param 0 = transposed parent + 1 deferred update (values)
// param 1 = transposed parent + 2 deferred updates (values)
// param 2 = full overwrite with broadcast update (values)
// param 3 = full overwrite with broadcast update (strides)
// FORM: slice_update_owner_1533 seeds=2 rank=2..2 param=0..3
static void f_slice_update_owner_1533(const row *r) {
    mlx_array a=in(r,0);
    mlx_array r0=make(r->dt,(int[]){1,4},2,r->seeds[1]);
    if(r->param==0 || r->param==1) {
        mlx_array at=mlx_array_new(), p=mlx_array_new(), b=mlx_array_new();
        OK(mlx_transpose(&at,a,s));
        OK(mlx_copy(&p,at,s));
        OK(mlx_transpose(&b,p,s));
        OK(mlx_slice_update(&b,b,r0,(int[]){0,0},2,(int[]){1,4},2,(int[]){1,1},2,s));
        if(r->param==1) {
            mlx_array r2=make(r->dt,(int[]){1,4},2,r->seeds[1]+7);
            OK(mlx_slice_update(&b,b,r2,(int[]){2,0},2,(int[]){3,4},2,(int[]){1,1},2,s));
            release(r2);
        }
        release(p);
        emit(r->id,b);
        release(b); release(at);
    } else {
        mlx_array src=mlx_array_new();
        OK(mlx_copy(&src,a,s));
        OK(mlx_array_eval(src));
        OK(mlx_slice_update(&src,src,r0,(int[]){0,0},2,(int[]){4,4},2,(int[]){1,1},2,s));
        if(r->param==2) emit(r->id,src);
        else emit_strides(r->id,src);
        release(src);
    }
    release(r0); release(a);
}
