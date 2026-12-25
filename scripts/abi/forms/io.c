// Parity forms for io (included via forms.inc; metadata parsed by parity.py).

// mlx_array_tostring inputs: ties at the seventh significant digit, both notations of %g and the
// values at their edges, signed zero, infinities, NaNs of both signs, subnormals, and float16 and
// bfloat16 rounding. Integer dtypes take the low bytes of print_ints, bool its low bit.
static const float print_floats[]={0.1f,-0.f,1e-5f,1e7f,INFINITY,-INFINITY,NAN,-NAN,1/3.f,123456789.f,
    1.5f,-2.25f,65504.f,3.14159265f,1e-40f,1.234565e-5f,1234565.f,1234575.f,1e16f,100000.f,999999.5f,
    1e-4f,9.99995e-5f,1e-45f,2.5f,1e20f,-1e-7f,65520.f,1.00390625f,1.01171875f,999999.f,9999995.f,
    123456.f,1234567.f,3.4028235e38f,1.17549435e-38f,-123.456f,6.1035156e-5f,5.9604645e-8f,2049.f};

static const int64_t print_ints[]={0,1,-1,7,-7,42,127,-128,128,255,256,-129,32767,-32768,65535,65536,
    2147483647,-2147483648LL,4294967295LL,4294967296LL,INT64_MAX,INT64_MIN,-2,1000000,123456789012LL,99,-100};

static size_t int_bytes(mlx_dtype dt) {
    switch(dt){
        case MLX_UINT8: case MLX_INT8: return 1;
        case MLX_UINT16: case MLX_INT16: return 2;
        case MLX_UINT32: case MLX_INT32: return 4;
        default: return 8;
    }
}

// Element i holds print value i+seed of its kind.
static mlx_array make_print(mlx_dtype dt,const int *dims,int rank,int seed) {
    const size_t nf=sizeof print_floats/sizeof print_floats[0],ni=sizeof print_ints/sizeof print_ints[0];
    size_t n=1;
    for(int i=0;i<rank;i++) n*=(size_t)dims[i];
    unsigned char *data=malloc(n*8+1);
    for(size_t i=0;i<n;i++){
        float f=print_floats[(i+seed)%nf];
        uint64_t u=(uint64_t)print_ints[(i+seed)%ni];
        switch(dt){
            case MLX_FLOAT32: memcpy(data+4*i,&f,4); break;
            case MLX_FLOAT16: { _Float16 h=(_Float16)f; memcpy(data+2*i,&h,2); break; }
            case MLX_BFLOAT16: { uint16_t b=bf16_bits(f); memcpy(data+2*i,&b,2); break; }
            case MLX_BOOL: data[i]=(unsigned char)(u&1); break;
            default: memcpy(data+int_bytes(dt)*i,&u,int_bytes(dt)); // little-endian low bytes
        }
    }
    mlx_array x=mlx_array_new_data(data,dims,rank,dt);
    free(data);
    return x;
}

// The row's print values (seeds[0] rotates them): param 0 as they are, 1 transposed, 2 broadcast
// along a new leading axis of 2.
// FORM: tostring seeds=1 rank=1..6 param=0..2
static void f_tostring(const row *r) {
    note_input(r,r->dt);
    mlx_array x=make_print(r->dt,r->dims,r->rank,r->seeds[0]),v=mlx_array_new();
    int wide[7]={2};
    memcpy(wide+1,r->dims,(size_t)r->rank*sizeof(int));
    if(r->param==1) OK(mlx_transpose(&v,x,s));
    if(r->param==2) OK(mlx_broadcast_to(&v,x,wide,r->rank+1,s));
    emit_string(r->id,r->param ? v : x);
    release(x); release(v);
}

// A 0-d array of the param dtype that holds print value seeds[0].
// FORM: tostring_scalar seeds=1 rank=0..0 param=dtype
static void f_tostring_scalar(const row *r) {
    mlx_array x=make_print((mlx_dtype)r->param,NULL,0,r->seeds[0]);
    emit_string(r->id,x);
    release(x);
}

// Empty arrays: param 0 is float32 (0), 1 bool (2,0,3), 2 bfloat16 (0,4).
// FORM: tostring_empty seeds=0 rank=0..0 param=0..2
static void f_tostring_empty(const row *r) {
    static const int shapes[][3]={{0},{2,0,3},{0,4}},ranks[]={1,3,2};
    static const mlx_dtype dts[]={MLX_FLOAT32,MLX_BOOL,MLX_BFLOAT16};
    mlx_array x=make_print(dts[r->param],shapes[r->param],ranks[r->param],0);
    emit_string(r->id,x);
    release(x);
}

typedef struct { int calls; char last[256]; } err_capture;

static void noop_dtor(void *data) { (void)data; }

static void capture_error(const char *msg,void *data) {
    err_capture *c=(err_capture *)data;
    ++c->calls;
    if(msg) { snprintf(c->last,sizeof c->last,"%s",msg); } else { c->last[0]=0; }
}

static void emit_saved_file(const char *id,int rc,const char *path) {
    uint8_t buf[4096];
    buf[0]=(uint8_t)(rc & 0xff);
    FILE *fp=fopen(path,"rb");
    size_t len=2;
    if(fp) {
        buf[1]=1;
        size_t n=fread(buf+2,1,sizeof(buf)-2,fp);
        fclose(fp);
        remove(path);
        len=2+n;
    } else {
        buf[1]=0;
    }
    int d=(int)len;
    mlx_array a=mlx_array_new_data(buf,&d,1,MLX_UINT8);
    emit(id,a);
    release(a);
}

// The input of the save rows: 0 as made, 1 transposed, 2 every other element of the last axis.
static mlx_array save_input(const row *r) {
    mlx_stream w=r->dt==MLX_FLOAT64?cpu_s:s;
    if(r->dt==MLX_FLOAT64) note_input(r,r->dt);
    mlx_array x=r->dt==MLX_FLOAT64?make_f64(r->dims,r->rank,r->seeds[0],false):in(r,0),v=mlx_array_new();
    if(r->param==0){ release(v); return x; }
    if(r->param==1) OK(mlx_transpose(&v,x,w));
    else {
        int start[6]={0},stride[6]={1,1,1,1,1,1};
        stride[r->rank-1]=2;
        OK(mlx_slice(&v,x,start,(size_t)r->rank,r->dims,(size_t)r->rank,stride,(size_t)r->rank,w));
    }
    release(x);
    return v;
}

// FORM: save_npy seeds=1 rank=1..6 param=0..2
static void f_save_npy(const row *r) {
    char dir[]="/tmp/qs-parity-npy-XXXXXX",path[96],full[96];
    if(!mkdtemp(dir)) exit(2);
    snprintf(path,sizeof path,"%s/out",dir);
    snprintf(full,sizeof full,"%s/out.npy",dir);
    mlx_array x=save_input(r);
    int rc=mlx_save(path,x);
    emit_saved_file(r->id,rc,full);
    rmdir(dir);
    release(x);
}

// FORM: save_npy_writer seeds=1 rank=1..6 param=0..2
static void f_save_npy_writer(const row *r) {
    static mem_io m; memset(&m,0,sizeof m);
    mlx_array x=save_input(r);
    mlx_io_writer w=mlx_io_writer_new(&m,mem_vtable);
    OK(mlx_save_writer(w,x));
    OK(mlx_io_writer_free(w));
    m.data[m.len++]=(uint8_t)m.freed;
    emit_bytes(r->id,m.data,m.len);
    release(x);
}

// FORM: load_npy_reader seeds=1 rank=1..6 param=0..2
static void f_load_npy_reader(const row *r) {
    static mem_io m; memset(&m,0,sizeof m);
    mlx_array x=save_input(r),y=mlx_array_new();
    mlx_io_writer w=mlx_io_writer_new(&m,mem_vtable);
    OK(mlx_save_writer(w,x));
    OK(mlx_io_writer_free(w));
    m.pos=0;
    mlx_io_reader rd=mlx_io_reader_new(&m,mem_vtable);
    OK(mlx_load_reader(&y,rd,cpu_s));
    OK(mlx_array_eval(y));
    OK(mlx_io_reader_free(rd));
    emit(r->id,y);
    release(y);
    release(x);
}

// FORM: safetensors_stream seeds=1 rank=1..6 param=0..2
static void f_safetensors_stream(const row *r) {
    static mem_io m; memset(&m,0,sizeof m);
    mlx_array x=save_input(r),y=mlx_array_new();
    mlx_map_string_to_array a=mlx_map_string_to_array_new(),b=mlx_map_string_to_array_new();
    mlx_map_string_to_string c=mlx_map_string_to_string_new(),d=mlx_map_string_to_string_new();
    OK(mlx_map_string_to_array_insert(a,"x",x));
    OK(mlx_map_string_to_string_insert(c,"k","v"));
    mlx_io_writer w=mlx_io_writer_new(&m,mem_vtable);
    OK(mlx_save_safetensors_writer(w,a,c));
    OK(mlx_io_writer_free(w));
    if(r->seeds[0]%2==0) { emit_bytes(r->id,m.data,m.len); }
    else {
        m.pos=0;
        mlx_io_reader rd=mlx_io_reader_new(&m,mem_vtable);
        OK(mlx_load_safetensors_reader(&b,&d,rd,cpu_s));
        OK(mlx_map_string_to_array_get(&y,b,"x"));
        OK(mlx_array_eval(y));
        OK(mlx_io_reader_free(rd));
        emit(r->id,y);
    }
    OK(mlx_map_string_to_array_free(a)); OK(mlx_map_string_to_array_free(b));
    OK(mlx_map_string_to_string_free(c)); OK(mlx_map_string_to_string_free(d));
    release(y);
    release(x);
}

// mlx_save_safetensors' file name rule, read back from the file system: x saved to <dir>/out and to
// <dir>/w.safetensors in a fresh directory; 1 where <dir>/out, <dir>/out.safetensors,
// <dir>/w.safetensors and <dir>/w.safetensors.safetensors exist.
// FORM: save_safetensors_suffix seeds=1 rank=1..6 param=-
static void f_save_safetensors_suffix(const row *r) {
    char dir[]="/tmp/qs-parity-save-XXXXXX";
    if(!mkdtemp(dir)) exit(2);
    mlx_array x=in(r,0);
    mlx_map_string_to_array m=mlx_map_string_to_array_new();
    mlx_map_string_to_string meta=mlx_map_string_to_string_new();
    OK(mlx_map_string_to_array_insert(m,"x",x));
    char out[96],w[96];
    snprintf(out,sizeof out,"%s/out",dir);
    snprintf(w,sizeof w,"%s/w.safetensors",dir);
    OK(mlx_save_safetensors(out,m,meta));
    OK(mlx_save_safetensors(w,m,meta));
    static const char *names[4]={"out","out.safetensors","w.safetensors","w.safetensors.safetensors"};
    int32_t exists[4];
    for(int i=0;i<4;i++){
        char p[128];
        snprintf(p,sizeof p,"%s/%s",dir,names[i]);
        exists[i]=access(p,F_OK)==0;
        remove(p);
    }
    rmdir(dir);
    emit_ints(r->id,exists,4);
    OK(mlx_map_string_to_string_free(meta));
    OK(mlx_map_string_to_array_free(m));
    release(x);
}

// P02: empty path "" becomes ".safetensors" in cwd and saves with rc 0.
// FORM: save_safetensors_empty_path seeds=1 rank=1..6 param=-
static void f_save_safetensors_empty_path(const row *r) {
    char old_cwd[1024];
    if(!getcwd(old_cwd,sizeof old_cwd)) exit(2);
    char dir[]="/tmp/qs-parity-p02-XXXXXX";
    if(!mkdtemp(dir)) exit(2);
    if(chdir(dir)!=0) exit(2);
    mlx_array x=in(r,0);
    mlx_map_string_to_array m=mlx_map_string_to_array_new();
    mlx_map_string_to_string meta=mlx_map_string_to_string_new();
    OK(mlx_map_string_to_array_insert(m,"x",x));
    mlx_set_error_handler(ignore_error,NULL,NULL);
    int rc=mlx_save_safetensors("",m,meta);
    mlx_set_error_handler(report_error,NULL,NULL);
    emit_saved_file(r->id,rc,".safetensors");
    if(chdir(old_cwd)!=0) exit(2);
    rmdir(dir);
    OK(mlx_map_string_to_string_free(meta));
    OK(mlx_map_string_to_array_free(m));
    release(x);
}

// H01: top-level header keys in bytewise order, with "__metadata__" sorted among tensor keys ("A" < "__metadata__" < "a").
// FORM: save_safetensors_header_key_order seeds=1 rank=1..6 param=-
static void f_save_safetensors_header_key_order(const row *r) {
    char dir[]="/tmp/qs-parity-h01-XXXXXX";
    if(!mkdtemp(dir)) exit(2);
    char out[128];
    snprintf(out,sizeof out,"%s/out.safetensors",dir);
    mlx_array x=in(r,0);
    mlx_map_string_to_array m=mlx_map_string_to_array_new();
    mlx_map_string_to_string meta=mlx_map_string_to_string_new();
    OK(mlx_map_string_to_array_insert(m,"a",x));
    OK(mlx_map_string_to_array_insert(m,"A",x));
    OK(mlx_map_string_to_string_insert(meta,"k","v"));
    int rc=mlx_save_safetensors(out,m,meta);
    emit_saved_file(r->id,rc,out);
    rmdir(dir);
    OK(mlx_map_string_to_string_free(meta));
    OK(mlx_map_string_to_array_free(m));
    release(x);
}

// H02: tensor entry fields in alphabetical order: data_offsets, dtype, shape.
// FORM: save_safetensors_entry_field_order seeds=1 rank=1..6 param=-
static void f_save_safetensors_entry_field_order(const row *r) {
    char dir[]="/tmp/qs-parity-h02-XXXXXX";
    if(!mkdtemp(dir)) exit(2);
    char out[128];
    snprintf(out,sizeof out,"%s/out.safetensors",dir);
    mlx_array x=in(r,0);
    mlx_map_string_to_array m=mlx_map_string_to_array_new();
    mlx_map_string_to_string meta=mlx_map_string_to_string_new();
    OK(mlx_map_string_to_array_insert(m,"a",x));
    OK(mlx_map_string_to_string_insert(meta,"k","v"));
    int rc=mlx_save_safetensors(out,m,meta);
    emit_saved_file(r->id,rc,out);
    rmdir(dir);
    OK(mlx_map_string_to_string_free(meta));
    OK(mlx_map_string_to_array_free(m));
    release(x);
}

// H03: empty metadata map writes "__metadata__":null.
// FORM: save_safetensors_empty_metadata seeds=1 rank=1..6 param=-
static void f_save_safetensors_empty_metadata(const row *r) {
    char dir[]="/tmp/qs-parity-h03-XXXXXX";
    if(!mkdtemp(dir)) exit(2);
    char out[128];
    snprintf(out,sizeof out,"%s/out.safetensors",dir);
    mlx_array x=in(r,0);
    mlx_map_string_to_array m=mlx_map_string_to_array_new();
    mlx_map_string_to_string meta=mlx_map_string_to_string_new();
    OK(mlx_map_string_to_array_insert(m,"a",x));
    int rc=mlx_save_safetensors(out,m,meta);
    emit_saved_file(r->id,rc,out);
    rmdir(dir);
    OK(mlx_map_string_to_string_free(meta));
    OK(mlx_map_string_to_array_free(m));
    release(x);
}

// H04: null metadata map fails with rc 1 and leaves no file.
// FORM: save_safetensors_null_metadata seeds=1 rank=1..6 param=-
static void f_save_safetensors_null_metadata(const row *r) {
    char dir[]="/tmp/qs-parity-h04-XXXXXX";
    if(!mkdtemp(dir)) exit(2);
    char out[128];
    snprintf(out,sizeof out,"%s/out.safetensors",dir);
    mlx_array x=in(r,0);
    mlx_map_string_to_array m=mlx_map_string_to_array_new();
    OK(mlx_map_string_to_array_insert(m,"a",x));
    mlx_map_string_to_string null_meta={NULL};
    mlx_set_error_handler(ignore_error,NULL,NULL);
    int rc=mlx_save_safetensors(out,m,null_meta);
    mlx_set_error_handler(report_error,NULL,NULL);
    int32_t res[2]={rc,access(out,F_OK)==0};
    remove(out);
    rmdir(dir);
    emit_ints(r->id,res,2);
    OK(mlx_map_string_to_array_free(m));
    release(x);
}

// H11: mlx_array_new_data for float64 returns non-NULL; saving float64 fails with "received invalid dtype", rc 1, no file.
// FORM: save_safetensors_float64 seeds=0 rank=0..0 param=-
static void f_save_safetensors_float64(const row *r) {
    char dir[]="/tmp/qs-parity-h11-XXXXXX";
    if(!mkdtemp(dir)) exit(2);
    char out[128];
    snprintf(out,sizeof out,"%s/out.safetensors",dir);
    mlx_device prev=mlx_device_new(),cpu=mlx_device_new_type(MLX_CPU,0);
    OK(mlx_get_default_device(&prev));
    OK(mlx_set_default_device(cpu));
    double vals[2]={1.0,2.0};
    int dims[1]={2};
    mlx_array f64=mlx_array_new_data(vals,dims,1,MLX_FLOAT64);
    mlx_map_string_to_array m=mlx_map_string_to_array_new();
    mlx_map_string_to_string meta=mlx_map_string_to_string_new();
    OK(mlx_map_string_to_array_insert(m,"f",f64));
    err_capture cap={0,{0}};
    mlx_set_error_handler(capture_error,&cap,noop_dtor);
    int rc=mlx_save_safetensors(out,m,meta);
    mlx_set_error_handler(report_error,NULL,NULL);
    OK(mlx_set_default_device(prev));
    OK(mlx_device_free(cpu));
    OK(mlx_device_free(prev));
    int32_t res[4]={f64.ctx!=NULL,rc,access(out,F_OK)==0,strstr(cap.last,"received invalid dtype")!=NULL};
    remove(out);
    rmdir(dir);
    emit_ints(r->id,res,4);
    OK(mlx_map_string_to_string_free(meta));
    OK(mlx_map_string_to_array_free(m));
    release(f64);
}

// H12: pack tensor data by descending element size, then name, so larger dtypes stay aligned.
// FORM: save_safetensors_data_order seeds=1 rank=1..6 param=-
static void f_save_safetensors_data_order(const row *r) {
    char dir[]="/tmp/qs-parity-h12-XXXXXX";
    if(!mkdtemp(dir)) exit(2);
    char out[128];
    snprintf(out,sizeof out,"%s/out.safetensors",dir);
    mlx_array f32=in(r,0);
    uint8_t u8v[3]={1,2,3};
    int u8d[1]={3};
    mlx_array u8=mlx_array_new_data(u8v,u8d,1,MLX_UINT8);
    mlx_map_string_to_array m=mlx_map_string_to_array_new();
    mlx_map_string_to_string meta=mlx_map_string_to_string_new();
    OK(mlx_map_string_to_array_insert(m,"a",u8));
    OK(mlx_map_string_to_array_insert(m,"b",f32));
    int rc=mlx_save_safetensors(out,m,meta);
    emit_saved_file(r->id,rc,out);
    rmdir(dir);
    OK(mlx_map_string_to_string_free(meta));
    OK(mlx_map_string_to_array_free(m));
    release(u8);
    release(f32);
}

// H19: invalid UTF-8 in tensor key, metadata key, or metadata value fails with rc 1 and leaves no file.
// FORM: save_safetensors_invalid_utf8 seeds=1 rank=1..6 param=-
static void f_save_safetensors_invalid_utf8(const row *r) {
    char dir[]="/tmp/qs-parity-h19-XXXXXX";
    if(!mkdtemp(dir)) exit(2);
    char p1[128],p2[128],p3[128];
    snprintf(p1,sizeof p1,"%s/k.safetensors",dir);
    snprintf(p2,sizeof p2,"%s/mv.safetensors",dir);
    snprintf(p3,sizeof p3,"%s/mk.safetensors",dir);
    mlx_array x=in(r,0);
    mlx_map_string_to_array m1=mlx_map_string_to_array_new();
    mlx_map_string_to_array m2=mlx_map_string_to_array_new();
    mlx_map_string_to_string empty_meta=mlx_map_string_to_string_new();
    mlx_map_string_to_string bad_mv=mlx_map_string_to_string_new();
    mlx_map_string_to_string bad_mk=mlx_map_string_to_string_new();
    OK(mlx_map_string_to_array_insert(m1,"\xff",x));
    OK(mlx_map_string_to_array_insert(m2,"a",x));
    OK(mlx_map_string_to_string_insert(bad_mv,"k","\xfe"));
    OK(mlx_map_string_to_string_insert(bad_mk,"\xfe","v"));
    mlx_set_error_handler(ignore_error,NULL,NULL);
    int rc1=mlx_save_safetensors(p1,m1,empty_meta);
    int rc2=mlx_save_safetensors(p2,m2,bad_mv);
    int rc3=mlx_save_safetensors(p3,m2,bad_mk);
    mlx_set_error_handler(report_error,NULL,NULL);
    int32_t res[6]={rc1,access(p1,F_OK)==0,rc2,access(p2,F_OK)==0,rc3,access(p3,F_OK)==0};
    remove(p1); remove(p2); remove(p3);
    rmdir(dir);
    emit_ints(r->id,res,6);
    OK(mlx_map_string_to_string_free(empty_meta));
    OK(mlx_map_string_to_string_free(bad_mv));
    OK(mlx_map_string_to_string_free(bad_mk));
    OK(mlx_map_string_to_array_free(m1));
    OK(mlx_map_string_to_array_free(m2));
    release(x);
}

// H20: tensor named "__metadata__" overwrites the metadata entry with rc 0.
// FORM: save_safetensors_metadata_tensor_name seeds=1 rank=1..6 param=-
static void f_save_safetensors_metadata_tensor_name(const row *r) {
    char dir[]="/tmp/qs-parity-h20-XXXXXX";
    if(!mkdtemp(dir)) exit(2);
    char out[128];
    snprintf(out,sizeof out,"%s/out.safetensors",dir);
    mlx_array x=in(r,0);
    mlx_map_string_to_array m=mlx_map_string_to_array_new();
    mlx_map_string_to_string meta=mlx_map_string_to_string_new();
    OK(mlx_map_string_to_array_insert(m,"__metadata__",x));
    OK(mlx_map_string_to_string_insert(meta,"k","v"));
    mlx_set_error_handler(ignore_error,NULL,NULL);
    int rc=mlx_save_safetensors(out,m,meta);
    mlx_set_error_handler(report_error,NULL,NULL);
    emit_saved_file(r->id,rc,out);
    rmdir(dir);
    OK(mlx_map_string_to_string_free(meta));
    OK(mlx_map_string_to_array_free(m));
    release(x);
}

// D09: empty tensor map writes stock's 32-byte file ({"__metadata__":null} padded to 24 bytes).
// FORM: save_safetensors_empty_map seeds=0 rank=0..0 param=-
static void f_save_safetensors_empty_map(const row *r) {
    char dir[]="/tmp/qs-parity-d09-XXXXXX";
    if(!mkdtemp(dir)) exit(2);
    char out[128];
    snprintf(out,sizeof out,"%s/out.safetensors",dir);
    mlx_map_string_to_array m=mlx_map_string_to_array_new();
    mlx_map_string_to_string meta=mlx_map_string_to_string_new();
    int rc=mlx_save_safetensors(out,m,meta);
    emit_saved_file(r->id,rc,out);
    rmdir(dir);
    OK(mlx_map_string_to_string_free(meta));
    OK(mlx_map_string_to_array_free(m));
}

// E04: error handler receives the current error's message, not an older latched message.
// FORM: save_safetensors_error_handler_current seeds=1 rank=1..6 param=-
static void f_save_safetensors_error_handler_current(const row *r) {
    char dir[]="/tmp/qs-parity-e04-XXXXXX";
    if(!mkdtemp(dir)) exit(2);
    char out[128];
    snprintf(out,sizeof out,"%s/out.safetensors",dir);
    mlx_array x=in(r,0),tmp_out=mlx_array_new();
    mlx_map_string_to_array null_m={NULL};
    mlx_map_string_to_string meta=mlx_map_string_to_string_new();
    err_capture cap={0,{0}};
    char msg1[256]={0},msg2[256]={0};
    mlx_set_error_handler(capture_error,&cap,noop_dtor);
    (void)mlx_bitwise_and(&tmp_out,x,x,s);
    snprintf(msg1,sizeof msg1,"%s",cap.last);
    (void)mlx_save_safetensors(out,null_m,meta);
    snprintf(msg2,sizeof msg2,"%s",cap.last);
    mlx_set_error_handler(report_error,NULL,NULL);
    remove(out);
    rmdir(dir);
    int32_t res[4]={cap.calls==2,msg1[0]!=0,msg2[0]!=0,strcmp(msg1,msg2)!=0};
    emit_ints(r->id,res,4);
    OK(mlx_map_string_to_string_free(meta));
    release(tmp_out);
    release(x);
}

// Loading: each row writes a fixture file with the same bytes on both providers, loads it and
// removes it. Element bytes are hashed (non-periodic); float elements keep a normal exponent
// (no NaN, infinity or denormal) so no copy can change their bits, and bool elements are 0 or 1.
static uint64_t mix64(uint64_t x) {
    x+=0x9e3779b97f4a7c15ull;
    x=(x^(x>>30))*0xbf58476d1ce4e5b9ull;
    x=(x^(x>>27))*0x94d049bb133111ebull;
    return x^(x>>31);
}

static void fill_elements(unsigned char *out,size_t count,mlx_dtype dt,int item,uint64_t salt) {
    for(size_t i=0;i<count;i++){
        uint64_t h=mix64(salt*0x100000001b3ull+i);
        unsigned char *e=out+i*item;
        for(int b=0;b<item;b++) e[b]=(unsigned char)(h>>(8*b));
        if(dt==MLX_FLOAT32||dt==MLX_FLOAT16||dt==MLX_BFLOAT16) e[item-1]=(unsigned char)((e[item-1]&0x9f)|0x20);
        else if(dt==MLX_BOOL) e[0]&=1;
    }
}

static size_t elem_count(const int *dims,int rank) {
    size_t n=1;
    for(int i=0;i<rank;i++) n*=(size_t)dims[i];
    return n;
}

static void temp_path(char *path,size_t size,const char *ext) {
    static int marker;
    int n=snprintf(path,size,"/tmp/qs_abi_load_%p%s",(void *)&marker,ext);
    assert(n>0 && (size_t)n<size);
}

static void write_file(const char *path,const unsigned char *bytes,size_t n) {
    FILE *f=fopen(path,"wb");
    if(!f || fwrite(bytes,1,n,f)!=n || fclose(f)!=0) { fprintf(stderr,"cannot write %s\n",path); exit(2); }
}

// One tensor per dtype stock loads (F8_E4M3 and F8_E8M0 load as uint8), and an empty one.
typedef struct { const char *name,*tag; mlx_dtype dt; int item,rank,dims[3]; } st_tensor;

static const st_tensor st_tensors[]={
    {"t_f32","F32",MLX_FLOAT32,4,2,{3,5}}, {"t_f16","F16",MLX_FLOAT16,2,1,{7}},
    {"t_bf16","BF16",MLX_BFLOAT16,2,3,{2,3,4}}, {"t_i64","I64",MLX_INT64,8,1,{5}},
    {"t_i32","I32",MLX_INT32,4,2,{4,3}}, {"t_i16","I16",MLX_INT16,2,1,{9}},
    {"t_i8","I8",MLX_INT8,1,2,{3,3}}, {"t_u64","U64",MLX_UINT64,8,2,{2,2}},
    {"t_u32","U32",MLX_UINT32,4,1,{6}}, {"t_u16","U16",MLX_UINT16,2,0,{0}},
    {"t_u8","U8",MLX_UINT8,1,1,{17}}, {"t_bool","BOOL",MLX_BOOL,1,1,{11}},
    {"t_f8e4m3","F8_E4M3",MLX_UINT8,1,2,{2,8}}, {"t_f8e8m0","F8_E8M0",MLX_UINT8,1,1,{5}},
    {"t_empty","F32",MLX_FLOAT32,4,2,{0,3}},
};

#define ST_COUNT (sizeof st_tensors/sizeof st_tensors[0])

static void load_fixture(mlx_map_string_to_array *arrays,mlx_map_string_to_string *meta) {
    char header[2048],path[96];
    size_t h=0,offset=0;
    h+=snprintf(header,sizeof header,"{\"__metadata__\":{\"format\":\"mlx\",\"note\":\"a \\\"quoted\\\" value\",\"empty\":\"\"}");
    for(size_t k=0;k<ST_COUNT;k++){
        const st_tensor *t=&st_tensors[k];
        size_t nb=elem_count(t->dims,t->rank)*t->item;
        h+=snprintf(header+h,sizeof header-h,",\"%s\":{\"dtype\":\"%s\",\"shape\":[",t->name,t->tag);
        for(int i=0;i<t->rank;i++) h+=snprintf(header+h,sizeof header-h,"%s%d",i?",":"",t->dims[i]);
        h+=snprintf(header+h,sizeof header-h,"],\"data_offsets\":[%zu,%zu]}",offset,offset+nb);
        offset+=nb;
    }
    h+=snprintf(header+h,sizeof header-h,"}");
    while(h%8) header[h++]=' ';
    assert(h<sizeof header);
    unsigned char *file=malloc(8+h+offset);
    for(int b=0;b<8;b++) file[b]=(unsigned char)((uint64_t)h>>(8*b));
    memcpy(file+8,header,h);
    offset=0;
    for(size_t k=0;k<ST_COUNT;k++){
        const st_tensor *t=&st_tensors[k];
        size_t n=elem_count(t->dims,t->rank);
        fill_elements(file+8+h+offset,n,t->dt,t->item,k+1);
        offset+=n*t->item;
    }
    temp_path(path,sizeof path,".safetensors");
    write_file(path,file,8+h+offset);
    free(file);
    OK(mlx_load_safetensors(arrays,meta,path,load_s));
    // Stock reads lazily through its open descriptor, so the name can go now.
    OK(remove(path));
}

// One tensor of the fixture (param = index in st_tensors), into maps that already exist.
// FORM: load_safetensors seeds=0 rank=0..0 param=0..13
static void f_load_safetensors(const row *r) {
    mlx_map_string_to_array arrays=mlx_map_string_to_array_new();
    mlx_map_string_to_string meta=mlx_map_string_to_string_new();
    load_fixture(&arrays,&meta);
    RUN(mlx_map_string_to_array_get(&y,arrays,st_tensors[r->param].name));
    OK(mlx_map_string_to_array_free(arrays));
    OK(mlx_map_string_to_string_free(meta));
}

typedef struct { const char *key,*value; int dt,rank,dims[3]; } map_entry;

static int entry_order(const void *a,const void *b) {
    return strcmp(((const map_entry *)a)->key,((const map_entry *)b)->key);
}

static int put_text(int32_t *out,int n,const char *text) {
    out[n++]=(int32_t)strlen(text);
    while(*text) out[n++]=(unsigned char)*text++;
    return n;
}

// Both maps walked with their iterators into empty handles, encoded in key order (stock iterates
// in hash order): counts and end codes, then each tensor's key, dtype and shape and each
// metadata key and value.
// FORM: load_safetensors_maps seeds=0 rank=0..0 param=-
static void f_load_safetensors_maps(const row *r) {
    mlx_map_string_to_array arrays={0};
    mlx_map_string_to_string meta={0};
    load_fixture(&arrays,&meta);
    map_entry entries[32],metas[8];
    int n_arrays=0,n_meta=0,rc,again;
    const char *key=NULL,*value=NULL;
    mlx_array v=mlx_array_new();
    mlx_map_string_to_array_iterator ai=mlx_map_string_to_array_iterator_new(arrays);
    while((rc=mlx_map_string_to_array_iterator_next(&key,&v,ai))==0){
        assert(n_arrays<32);
        map_entry *e=&entries[n_arrays++];
        e->key=key; e->dt=mlx_array_dtype(v); e->rank=(int)mlx_array_ndim(v);
        for(int i=0;i<e->rank && i<3;i++) e->dims[i]=mlx_array_dim(v,i);
    }
    again=mlx_map_string_to_array_iterator_next(&key,&v,ai);
    OK(mlx_map_string_to_array_iterator_free(ai));
    int32_t out[1024];
    int n=0;
    out[n++]=n_arrays; out[n++]=rc; out[n++]=again;
    qsort(entries,n_arrays,sizeof entries[0],entry_order);
    for(int k=0;k<n_arrays;k++){
        n=put_text(out,n,entries[k].key);
        out[n++]=entries[k].dt; out[n++]=entries[k].rank;
        for(int i=0;i<entries[k].rank && i<3;i++) out[n++]=entries[k].dims[i];
    }
    mlx_map_string_to_string_iterator si=mlx_map_string_to_string_iterator_new(meta);
    while((rc=mlx_map_string_to_string_iterator_next(&key,&value,si))==0){
        assert(n_meta<8);
        metas[n_meta].key=key; metas[n_meta++].value=value;
    }
    again=mlx_map_string_to_string_iterator_next(&key,&value,si);
    OK(mlx_map_string_to_string_iterator_free(si));
    out[n++]=n_meta; out[n++]=rc; out[n++]=again;
    qsort(metas,n_meta,sizeof metas[0],entry_order);
    for(int k=0;k<n_meta;k++){ n=put_text(out,n,metas[k].key); n=put_text(out,n,metas[k].value); }
    assert(n<=1024);
    emit_ints(r->id,out,n);
    release(v);
    OK(mlx_map_string_to_array_free(arrays));
    OK(mlx_map_string_to_string_free(meta));
}

// .npy files (param = index in npy_cases): every descr stock reads (incl. big-endian and the
// bfloat16 'V2'), fortran_order, a scalar, a version 2 header and stock's two-character skip,
// which reads the shape "(2,3)" as (2,).
typedef struct { const char *descr; mlx_dtype dt; int item; const char *shape; int count,version,fortran; } npy_case;

static const npy_case npy_cases[]={
    {"<f4",MLX_FLOAT32,4,"(3, 4)",12,1,0}, {"<f2",MLX_FLOAT16,2,"(5,)",5,1,0},
    {"<V2",MLX_BFLOAT16,2,"(2, 3)",6,1,0}, {"<i8",MLX_INT64,8,"(4,)",4,1,0},
    {"<i4",MLX_INT32,4,"(2, 2, 2)",8,1,0}, {"<i2",MLX_INT16,2,"(3,)",3,1,0},
    {"|i1",MLX_INT8,1,"(7,)",7,1,0}, {"<u8",MLX_UINT64,8,"(3,)",3,1,0},
    {"<u4",MLX_UINT32,4,"(5,)",5,1,0}, {"<u2",MLX_UINT16,2,"(2, 3)",6,1,0},
    {"|u1",MLX_UINT8,1,"(9,)",9,1,0}, {"|b1",MLX_BOOL,1,"(6,)",6,1,0},
    {">f4",MLX_FLOAT32,4,"(2, 3)",6,1,0}, {">i2",MLX_INT16,2,"(4,)",4,1,0},
    {">V2",MLX_BFLOAT16,2,"(3,)",3,1,0}, {"<f4",MLX_FLOAT32,4,"(3, 4)",12,1,1},
    {"<i4",MLX_INT32,4,"()",1,1,0}, {"<f4",MLX_FLOAT32,4,"(2, 5)",10,2,0},
    {"<u2",MLX_UINT16,2,"(2,3)",6,1,0},
};

// FORM: load_npy seeds=0 rank=0..0 param=0..18
static void f_load_npy(const row *r) {
    const npy_case *c=&npy_cases[r->param];
    char header[256],path[96];
    int h=snprintf(header,sizeof header,"{'descr': '%s', 'fortran_order': %s, 'shape': %s, }",
                   c->descr,c->fortran?"True":"False",c->shape);
    size_t prefix=c->version==1?10:12;
    while((prefix+h+1)%64) header[h++]=' ';
    header[h++]='\n';
    size_t nb=(size_t)c->count*c->item;
    unsigned char *file=malloc(prefix+h+nb);
    memcpy(file,"\x93NUMPY",6);
    file[6]=(unsigned char)c->version; file[7]=0;
    for(size_t b=0;b<prefix-8;b++) file[8+b]=(unsigned char)(h>>(8*b));
    memcpy(file+prefix,header,h);
    unsigned char *data=file+prefix+h;
    fill_elements(data,c->count,c->dt,c->item,100+r->param);
    if(c->descr[0]=='>')
        for(int i=0;i<c->count;i++)
            for(int b=0;b<c->item/2;b++){
                unsigned char t=data[i*c->item+b];
                data[i*c->item+b]=data[i*c->item+c->item-1-b];
                data[i*c->item+c->item-1-b]=t;
            }
    temp_path(path,sizeof path,".npy");
    write_file(path,file,prefix+h+nb);
    free(file);
    RUN(mlx_load(&y,path,load_s));
    OK(remove(path));
}

// FORM: complex64_io_1484 seeds=0 rank=0..0 param=0..3
static void f_complex64_io_1484(const row *r) {
    static const float cv[12]={1.5f,-2.25f, 3.0f,4.5f, -0.5f,0.25f, 7.0f,-8.0f, 0.25f,0.5f, -1.25f,2.75f};
    mlx_array a=mlx_array_new_data(cv,(int[]){2,2},2,MLX_COMPLEX64);
    if(r->param==0) {
        static mem_io m; memset(&m,0,sizeof m);
        mlx_io_writer w=mlx_io_writer_new(&m,mem_vtable);
        OK(mlx_save_writer(w,a));
        OK(mlx_io_writer_free(w));
        m.pos=0;
        mlx_io_reader rd=mlx_io_reader_new(&m,mem_vtable);
        RUN(mlx_load_reader(&y,rd,load_s));
        OK(mlx_io_reader_free(rd));
        release(a);
        return;
    }
    if(r->param==2 || r->param==3) {
        // param=2: Fortran-order `<c8` (2, 3); param=3: big-endian `>c8` (2, 3).
        const int fortran=(r->param==2);
        const int big=(r->param==3);
        char header[256];
        int h=snprintf(header,sizeof header,"{'descr': '%s', 'fortran_order': %s, 'shape': (2, 3), }",
                       big?">c8":"<c8",fortran?"True":"False");
        size_t prefix=10;
        while((prefix+h+1)%64) header[h++]=' ';
        header[h++]='\n';
        size_t nb=6*8;
        static mem_io m; memset(&m,0,sizeof m);
        memcpy(m.data,"\x93NUMPY",6);
        m.data[6]=1; m.data[7]=0;
        m.data[8]=(unsigned char)(h&0xff); m.data[9]=(unsigned char)((h>>8)&0xff);
        memcpy(m.data+prefix,header,(size_t)h);
        unsigned char *data=m.data+prefix+h;
        memcpy(data,cv,nb);
        if(big) {
            for(int i=0;i<6;i++) {
                for(int b=0;b<4;b++) {
                    unsigned char t=data[i*8+b];
                    data[i*8+b]=data[i*8+7-b];
                    data[i*8+7-b]=t;
                }
            }
        }
        m.len=prefix+(size_t)h+nb;
        m.pos=0;
        mlx_io_reader rd=mlx_io_reader_new(&m,mem_vtable);
        RUN(mlx_load_reader(&y,rd,load_s));
        OK(mlx_io_reader_free(rd));
        release(a);
        return;
    }
    static mem_io m; memset(&m,0,sizeof m);
    mlx_map_string_to_array sm=mlx_map_string_to_array_new();
    mlx_map_string_to_string mm=mlx_map_string_to_string_new();
    OK(mlx_map_string_to_array_insert(sm,"z",a));
    mlx_io_writer w=mlx_io_writer_new(&m,mem_vtable);
    OK(mlx_save_safetensors_writer(w,sm,mm));
    OK(mlx_io_writer_free(w));
    m.pos=0;
    mlx_io_reader rd=mlx_io_reader_new(&m,mem_vtable);
    mlx_map_string_to_array lm=mlx_map_string_to_array_new();
    mlx_map_string_to_string lmm=mlx_map_string_to_string_new();
    OK(mlx_load_safetensors_reader(&lm,&lmm,rd,load_s));
    OK(mlx_io_reader_free(rd));
    RUN(mlx_map_string_to_array_get(&y,lm,"z"));
    OK(mlx_map_string_to_array_free(lm));
    OK(mlx_map_string_to_string_free(lmm));
    OK(mlx_map_string_to_array_free(sm));
    OK(mlx_map_string_to_string_free(mm));
    release(a);
}

static void gguf_put_u32(unsigned char *buf,size_t *pos,uint32_t v) {
    for(int i=0;i<4;i++) buf[(*pos)++]=(unsigned char)(v>>(8*i));
}
static void gguf_put_u64(unsigned char *buf,size_t *pos,uint64_t v) {
    for(int i=0;i<8;i++) buf[(*pos)++]=(unsigned char)(v>>(8*i));
}
static void gguf_put_str(unsigned char *buf,size_t *pos,const char *s) {
    uint64_t n=(uint64_t)strlen(s);
    gguf_put_u64(buf,pos,n);
    memcpy(buf+*pos,s,(size_t)n);
    *pos+=(size_t)n;
}
static void gguf_pad32(unsigned char *buf,size_t *pos) {
    while((*pos)%32) buf[(*pos)++]=0;
}

// FORM: load_gguf_1484 seeds=0 rank=0..0 param=0..11
static void f_load_gguf_1484(const row *r) {
    if(r->param==5) {
        mlx_io_gguf g=mlx_io_gguf_new();
        float av[2]={1.5f,-2.25f};
        mlx_array a=mlx_array_new_data(av,(int[]){2},1,MLX_FLOAT32);
        int32_t mv[2]={7,-9};
        mlx_array ma=mlx_array_new_data(mv,(int[]){2},1,MLX_INT32);
        const char *sv[2]={"alpha","beta"};
        mlx_vector_string vs=mlx_vector_string_new_data(sv,2);
        OK(mlx_io_gguf_set_array(g,"w",a));
        OK(mlx_io_gguf_set_metadata_array(g,"m_arr",ma));
        OK(mlx_io_gguf_set_metadata_string(g,"m_str","hello"));
        OK(mlx_io_gguf_set_metadata_vector_string(g,"m_vs",vs));

        mlx_vector_string keys=mlx_vector_string_new();
        OK(mlx_io_gguf_get_keys(&keys,g));
        bool ha=false,hs=false,hv=false;
        int rc_ha=mlx_io_gguf_has_metadata_array(&ha,g,"m_arr");
        int rc_hs=mlx_io_gguf_has_metadata_string(&hs,g,"m_str");
        int rc_hv=mlx_io_gguf_has_metadata_vector_string(&hv,g,"m_vs");
        mlx_array got_a=mlx_array_new(),got_ma=mlx_array_new();
        mlx_string got_s=mlx_string_new();
        mlx_vector_string got_vs=mlx_vector_string_new();
        OK(mlx_io_gguf_get_array(&got_a,g,"w"));
        OK(mlx_io_gguf_get_metadata_array(&got_ma,g,"m_arr"));
        OK(mlx_io_gguf_get_metadata_string(&got_s,g,"m_str"));
        OK(mlx_io_gguf_get_metadata_vector_string(&got_vs,g,"m_vs"));
        char *vs0=NULL,*vs1=NULL;
        OK(mlx_vector_string_get(&vs0,got_vs,0));
        OK(mlx_vector_string_get(&vs1,got_vs,1));
        int32_t out[64];
        int n=0;
        out[n++]=(int32_t)mlx_vector_string_size(keys);
        out[n++]=rc_ha; out[n++]=ha?1:0;
        out[n++]=rc_hs; out[n++]=hs?1:0;
        out[n++]=rc_hv; out[n++]=hv?1:0;
        { const float *ap=mlx_array_data_float32(got_a); int32_t b0,b1; memcpy(&b0,&ap[0],4); memcpy(&b1,&ap[1],4); out[n++]=b0; out[n++]=b1; }
        out[n++]=mlx_array_data_int32(got_ma)[0];
        out[n++]=mlx_array_data_int32(got_ma)[1];
        n=put_text(out,n,mlx_string_data(got_s));
        n=put_text(out,n,vs0);
        n=put_text(out,n,vs1);
        emit_ints(r->id,out,n);
        OK(mlx_vector_string_free(got_vs));
        OK(mlx_string_free(got_s));
        release(got_ma); release(got_a);
        OK(mlx_vector_string_free(keys));
        OK(mlx_vector_string_free(vs));
        release(ma); release(a);
        OK(mlx_io_gguf_free(g));
        return;
    }

    unsigned char buf[4096];
    size_t pos=0;
    memcpy(buf,"GGUF",4); pos=4;
    gguf_put_u32(buf,&pos,3);

    if(r->param<=2) {
        const uint32_t tid=(r->param==0)?2u:((r->param==1)?3u:8u);
        const int bits=(r->param==2)?8:4;
        gguf_put_u64(buf,&pos,1);
        gguf_put_u64(buf,&pos,0);
        gguf_put_str(buf,&pos,"tensor.weight");
        gguf_put_u32(buf,&pos,2);
        gguf_put_u64(buf,&pos,64);
        gguf_put_u64(buf,&pos,2);
        gguf_put_u32(buf,&pos,tid);
        gguf_put_u64(buf,&pos,0);
        gguf_pad32(buf,&pos);
        const uint16_t d_f16=0x3800;
        const uint16_t m_f16=0xBD00;
        for(int blk=0;blk<4;blk++) {
            buf[pos++]=(unsigned char)(d_f16&0xff);
            buf[pos++]=(unsigned char)(d_f16>>8);
            if(tid==3) {
                buf[pos++]=(unsigned char)(m_f16&0xff);
                buf[pos++]=(unsigned char)(m_f16>>8);
            }
            if(tid==8) {
                for(int j=0;j<32;j++) buf[pos++]=(unsigned char)((int8_t)(((blk*31+j*7)%255)-128));
            } else {
                for(int j=0;j<16;j++) {
                    unsigned char lo=(unsigned char)((blk*3+j)&0x0f);
                    unsigned char hi=(unsigned char)((blk*5+j+3)&0x0f);
                    buf[pos++]=(unsigned char)(lo|(hi<<4));
                }
            }
        }
        char path[256];
        temp_path(path,sizeof path,".gguf");
        write_file(path,buf,pos);
        mlx_io_gguf g=mlx_io_gguf_new();
        OK(mlx_load_gguf(&g,path,load_s));
        OK(remove(path));
        mlx_array w=mlx_array_new(),sc=mlx_array_new(),bi=mlx_array_new();
        OK(mlx_io_gguf_get_array(&w,g,"tensor.weight"));
        OK(mlx_io_gguf_get_array(&sc,g,"tensor.scales"));
        OK(mlx_io_gguf_get_array(&bi,g,"tensor.biases"));
        mlx_optional_int gs={32,true},bt={bits,true};
        mlx_optional_dtype dt={MLX_FLOAT32,true};
        RUN(mlx_dequantize(&y,w,sc,bi,gs,bt,"affine",none,dt,s));
        release(bi); release(sc); release(w);
        OK(mlx_io_gguf_free(g));
        return;
    }

    if(r->param==3) {
        gguf_put_u64(buf,&pos,4);
        gguf_put_u64(buf,&pos,0);
        gguf_put_str(buf,&pos,"a_f32");
        gguf_put_u32(buf,&pos,2); gguf_put_u64(buf,&pos,3); gguf_put_u64(buf,&pos,2);
        gguf_put_u32(buf,&pos,0); gguf_put_u64(buf,&pos,0);
        gguf_put_str(buf,&pos,"b_f16");
        gguf_put_u32(buf,&pos,1); gguf_put_u64(buf,&pos,4);
        gguf_put_u32(buf,&pos,1); gguf_put_u64(buf,&pos,32);
        gguf_put_str(buf,&pos,"c_i32");
        gguf_put_u32(buf,&pos,1); gguf_put_u64(buf,&pos,3);
        gguf_put_u32(buf,&pos,26); gguf_put_u64(buf,&pos,64);
        gguf_put_str(buf,&pos,"d_scalar");
        gguf_put_u32(buf,&pos,0);
        gguf_put_u32(buf,&pos,0); gguf_put_u64(buf,&pos,96);
        gguf_pad32(buf,&pos);
        size_t data0=pos;
        float fv[6]={1.5f,-2.25f,3.0f,0.5f,-0.125f,7.75f};
        memcpy(buf+data0,fv,sizeof fv);
        uint16_t hv[4]={0x3c00,0xc000,0x3800,0x4200};
        memcpy(buf+data0+32,hv,sizeof hv);
        int32_t iv[3]={-11,0,42};
        memcpy(buf+data0+64,iv,sizeof iv);
        float sv=4.75f;
        memcpy(buf+data0+96,&sv,sizeof sv);
        pos=data0+96+sizeof sv;

        char path[256];
        temp_path(path,sizeof path,".gguf");
        write_file(path,buf,pos);
        mlx_io_gguf g=mlx_io_gguf_new();
        OK(mlx_load_gguf(&g,path,load_s));
        OK(remove(path));
        mlx_vector_string keys=mlx_vector_string_new();
        OK(mlx_io_gguf_get_keys(&keys,g));
        mlx_array a=mlx_array_new(),b=mlx_array_new(),c=mlx_array_new(),d0=mlx_array_new(),miss=mlx_array_new();
        OK(mlx_io_gguf_get_array(&a,g,"a_f32"));
        OK(mlx_io_gguf_get_array(&b,g,"b_f16"));
        OK(mlx_io_gguf_get_array(&c,g,"c_i32"));
        OK(mlx_io_gguf_get_array(&d0,g,"d_scalar"));
        int rc_miss=mlx_io_gguf_get_array(&miss,g,"nope");
        int32_t out[32]; int n=0;
        out[n++]=(int32_t)mlx_vector_string_size(keys);
        out[n++]=rc_miss;
        out[n++]=(int32_t)mlx_array_ndim(a); out[n++]=mlx_array_dim(a,0); out[n++]=mlx_array_dim(a,1);
        const float *ap=mlx_array_data_float32(a);
        for(int i=0;i<6;i++) { int32_t bits; memcpy(&bits,&ap[i],4); out[n++]=bits; }
        const uint16_t *bp=(const uint16_t*)mlx_array_data_float16(b);
        for(int i=0;i<4;i++) out[n++]=(int32_t)bp[i];
        const int32_t *cp=mlx_array_data_int32(c);
        for(int i=0;i<3;i++) out[n++]=cp[i];
        out[n++]=(int32_t)mlx_array_ndim(d0);
        { float sgot=mlx_array_data_float32(d0)[0]; int32_t sb; memcpy(&sb,&sgot,4); out[n++]=sb; }
        emit_ints(r->id,out,n);
        release(miss); release(d0); release(c); release(b); release(a);
        OK(mlx_vector_string_free(keys));
        OK(mlx_io_gguf_free(g));
        return;
    }

    if(r->param==4) {
        gguf_put_u64(buf,&pos,0);
        gguf_put_u64(buf,&pos,7);
        gguf_put_str(buf,&pos,"k_u32"); gguf_put_u32(buf,&pos,4); gguf_put_u32(buf,&pos,1234);
        gguf_put_str(buf,&pos,"k_str"); gguf_put_u32(buf,&pos,8); gguf_put_str(buf,&pos,"llama");
        gguf_put_str(buf,&pos,"k_vstr"); gguf_put_u32(buf,&pos,9); gguf_put_u32(buf,&pos,8); gguf_put_u64(buf,&pos,2);
        gguf_put_str(buf,&pos,"tok0"); gguf_put_str(buf,&pos,"tok1");
        gguf_put_str(buf,&pos,"k_i32arr"); gguf_put_u32(buf,&pos,9); gguf_put_u32(buf,&pos,5); gguf_put_u64(buf,&pos,3);
        gguf_put_u32(buf,&pos,(uint32_t)-5); gguf_put_u32(buf,&pos,0); gguf_put_u32(buf,&pos,9);
        gguf_put_str(buf,&pos,"k_dup"); gguf_put_u32(buf,&pos,4); gguf_put_u32(buf,&pos,1);
        gguf_put_str(buf,&pos,"k_dup"); gguf_put_u32(buf,&pos,4); gguf_put_u32(buf,&pos,2);
        // Last: stock steps over a float64 value by the size of the float32 it makes, so it misreads what follows.
        gguf_put_str(buf,&pos,"k_f64"); gguf_put_u32(buf,&pos,12);
        { double dv=2.5; uint64_t db; memcpy(&db,&dv,8); gguf_put_u64(buf,&pos,db); }
        gguf_pad32(buf,&pos);

        char path[256];
        temp_path(path,sizeof path,".gguf");
        write_file(path,buf,pos);
        mlx_io_gguf g=mlx_io_gguf_new();
        OK(mlx_load_gguf(&g,path,load_s));
        OK(remove(path));

        bool f1=false,f2=false,f3=false,f4=false,f5=false;
        int r_ha=mlx_io_gguf_has_metadata_array(&f1,g,"k_u32");
        int r_hs=mlx_io_gguf_has_metadata_string(&f2,g,"k_str");
        int r_hv=mlx_io_gguf_has_metadata_vector_string(&f3,g,"k_vstr");
        int r_hwrong=mlx_io_gguf_has_metadata_string(&f4,g,"k_u32");
        int r_hmiss=mlx_io_gguf_has_metadata_array(&f5,g,"no_such");

        mlx_array a_u32=mlx_array_new(),a_f64=mlx_array_new(),a_arr=mlx_array_new(),a_dup=mlx_array_new();
        mlx_string s_val=mlx_string_new();
        mlx_vector_string vs_val=mlx_vector_string_new();
        OK(mlx_io_gguf_get_metadata_array(&a_u32,g,"k_u32"));
        OK(mlx_io_gguf_get_metadata_array(&a_f64,g,"k_f64"));
        OK(mlx_io_gguf_get_metadata_array(&a_arr,g,"k_i32arr"));
        OK(mlx_io_gguf_get_metadata_array(&a_dup,g,"k_dup"));
        OK(mlx_io_gguf_get_metadata_string(&s_val,g,"k_str"));
        OK(mlx_io_gguf_get_metadata_vector_string(&vs_val,g,"k_vstr"));
        int r_gwrong=mlx_io_gguf_get_metadata_string(&s_val,g,"k_u32");
        int r_gmiss=mlx_io_gguf_get_metadata_array(&a_u32,g,"no_such");

        int32_t out[64]; int n=0;
        out[n++]=r_ha; out[n++]=f1?1:0;
        out[n++]=r_hs; out[n++]=f2?1:0;
        out[n++]=r_hv; out[n++]=f3?1:0;
        out[n++]=r_hwrong; out[n++]=f4?1:0;
        out[n++]=r_hmiss; out[n++]=f5?1:0;
        out[n++]=r_gwrong; out[n++]=r_gmiss;
        out[n++]=(int32_t)mlx_array_data_uint32(a_u32)[0];
        out[n++]=(int32_t)mlx_array_dtype(a_f64);
        { float fv=mlx_array_data_float32(a_f64)[0]; int32_t fb; memcpy(&fb,&fv,4); out[n++]=fb; }
        out[n++]=mlx_array_data_int32(a_arr)[0];
        out[n++]=mlx_array_data_int32(a_arr)[1];
        out[n++]=mlx_array_data_int32(a_arr)[2];
        out[n++]=(int32_t)mlx_array_data_uint32(a_dup)[0];
        n=put_text(out,n,mlx_string_data(s_val));
        char *v0=NULL,*v1=NULL;
        OK(mlx_vector_string_get(&v0,vs_val,0));
        OK(mlx_vector_string_get(&v1,vs_val,1));
        n=put_text(out,n,v0);
        n=put_text(out,n,v1);
        emit_ints(r->id,out,n);
        OK(mlx_vector_string_free(vs_val));
        OK(mlx_string_free(s_val));
        release(a_dup); release(a_arr); release(a_f64); release(a_u32);
        OK(mlx_io_gguf_free(g));
        return;
    }

    if(r->param==6) {
        static const uint16_t bf[16]={
            0x0000,0x8000,0x3f80,0xbf80,0x3e99,0xbe99,0x4049,0xc125,
            0x3880,0x3780,0x3680,0x3301,0x477f,0x4780,0xc780,0x3f81
        };
        gguf_put_u64(buf,&pos,1);
        gguf_put_u64(buf,&pos,0);
        gguf_put_str(buf,&pos,"t_bf16");
        gguf_put_u32(buf,&pos,1); gguf_put_u64(buf,&pos,16);
        gguf_put_u32(buf,&pos,30); gguf_put_u64(buf,&pos,0);
        gguf_pad32(buf,&pos);
        for(int i=0;i<16;i++) { buf[pos++]=(unsigned char)(bf[i]&0xff); buf[pos++]=(unsigned char)(bf[i]>>8); }
        char path[256];
        temp_path(path,sizeof path,".gguf");
        write_file(path,buf,pos);
        mlx_io_gguf g=mlx_io_gguf_new();
        OK(mlx_load_gguf(&g,path,load_s));
        OK(remove(path));
        mlx_array t=mlx_array_new();
        OK(mlx_io_gguf_get_array(&t,g,"t_bf16"));
        emit(r->id,t);
        release(t);
        OK(mlx_io_gguf_free(g));
        return;
    }

    if(r->param>=7 && r->param<=9) {
        const uint32_t tid=(r->param==7)?10u:((r->param==8)?12u:14u);
        gguf_put_u64(buf,&pos,1);
        gguf_put_u64(buf,&pos,0);
        gguf_put_str(buf,&pos,"t_kquant");
        gguf_put_u32(buf,&pos,2); gguf_put_u64(buf,&pos,256); gguf_put_u64(buf,&pos,2);
        gguf_put_u32(buf,&pos,tid); gguf_put_u64(buf,&pos,0);
        gguf_pad32(buf,&pos);
        const uint16_t ds[2]={0x34CD,0x3666};
        const uint16_t dmins[2]={0x319A,0x32CD};
        for(int blk=0;blk<2;blk++) {
            uint16_t d=ds[blk],dm=dmins[blk];
            if(tid==10u) {
                for(int i=0;i<16;i++) buf[pos++]=(unsigned char)((((i*3+blk*5+1)&0x0f))|((((i*7+blk*3+2)&0x0f)<<4)));
                for(int i=0;i<64;i++) buf[pos++]=(unsigned char)((i*37+blk*53+11)&0xff);
                buf[pos++]=(unsigned char)(d&0xff); buf[pos++]=(unsigned char)(d>>8);
                buf[pos++]=(unsigned char)(dm&0xff); buf[pos++]=(unsigned char)(dm>>8);
            } else if(tid==12u) {
                buf[pos++]=(unsigned char)(d&0xff); buf[pos++]=(unsigned char)(d>>8);
                buf[pos++]=(unsigned char)(dm&0xff); buf[pos++]=(unsigned char)(dm>>8);
                for(int i=0;i<12;i++) buf[pos++]=(unsigned char)((i*29+blk*41+17)&0xff);
                for(int i=0;i<128;i++) buf[pos++]=(unsigned char)((i*19+blk*31+7)&0xff);
            } else {
                for(int i=0;i<128;i++) buf[pos++]=(unsigned char)((i*23+blk*37+5)&0xff);
                for(int i=0;i<64;i++) buf[pos++]=(unsigned char)((i*43+blk*17+3)&0xff);
                for(int i=0;i<16;i++) {
                    int8_t sc=(int8_t)(((i*9+blk*5)%25)-12);
                    buf[pos++]=(unsigned char)sc;
                }
                buf[pos++]=(unsigned char)(d&0xff); buf[pos++]=(unsigned char)(d>>8);
            }
        }
        char path[256];
        temp_path(path,sizeof path,".gguf");
        write_file(path,buf,pos);
        mlx_io_gguf g=mlx_io_gguf_new();
        OK(mlx_load_gguf(&g,path,load_s));
        OK(remove(path));
        mlx_array t=mlx_array_new();
        OK(mlx_io_gguf_get_array(&t,g,"t_kquant"));
        emit(r->id,t);
        release(t);
        OK(mlx_io_gguf_free(g));
        return;
    }

    const uint32_t bad_tid=(r->param==10)?11u:13u;
    const size_t bad_len=(r->param==10)?110u:176u;
    gguf_put_u64(buf,&pos,1);
    gguf_put_u64(buf,&pos,0);
    gguf_put_str(buf,&pos,"t_badk");
    gguf_put_u32(buf,&pos,1); gguf_put_u64(buf,&pos,256);
    gguf_put_u32(buf,&pos,bad_tid); gguf_put_u64(buf,&pos,0);
    gguf_pad32(buf,&pos);
    memset(buf+pos,0x11,bad_len);
    pos+=bad_len;
    char path[256];
    temp_path(path,sizeof path,".gguf");
    write_file(path,buf,pos);
    mlx_io_gguf g=mlx_io_gguf_new();
    mlx_set_error_handler(ignore_error,NULL,NULL);
    REFUSAL(mlx_load_gguf(&g,path,load_s));
    mlx_set_error_handler(report_error,NULL,NULL);
    OK(remove(path));
    OK(mlx_io_gguf_free(g));
}
