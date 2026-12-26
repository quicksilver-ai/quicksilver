// Parity forms for runtime (included via forms.inc; metadata parsed by parity.py).

// FORM: array_equal seeds=2 rank=1..6 param=-
XB_FORM(f_array_equal,mlx_array_equal(&y,x,b,false,s))

// Set a new CPU stream as the CPU default, then the GPU stream as the GPU default, then restore
// the CPU default. Each get_default_stream must return the stream set for that device.
// FORM: default_stream seeds=0 rank=0..0 param=-
static void f_default_stream(const row *r) {
    mlx_device cpu=mlx_device_new_type(MLX_CPU,0),gpu=mlx_device_new_type(MLX_GPU,0);
    mlx_stream old_cpu=mlx_stream_new(),fresh=mlx_stream_new_device(cpu),got=mlx_stream_new();
    int32_t v[4];
    OK(mlx_get_default_stream(&old_cpu,cpu));
    OK(mlx_set_default_stream(fresh));
    OK(mlx_get_default_stream(&got,cpu)); v[0]=mlx_stream_equal(got,fresh);
    OK(mlx_get_default_stream(&got,gpu)); v[1]=mlx_stream_equal(got,s);
    OK(mlx_set_default_stream(s));
    OK(mlx_get_default_stream(&got,gpu)); v[2]=mlx_stream_equal(got,s);
    OK(mlx_set_default_stream(old_cpu));
    OK(mlx_get_default_stream(&got,cpu)); v[3]=mlx_stream_equal(got,old_cpu);
    emit_ints(r->id,v,4);
    OK(mlx_stream_free(old_cpu)); OK(mlx_stream_free(fresh)); OK(mlx_stream_free(got));
    OK(mlx_device_free(cpu)); OK(mlx_device_free(gpu));
}

// FORM: thread_local_stream seeds=1 rank=1..6 param=-
static void f_thread_local_stream(const row *r) {
    mlx_device dev=mlx_device_new_type(MLX_GPU,0);
    mlx_stream_thread_local tls=mlx_stream_thread_local_new(dev),copy=mlx_stream_thread_local_new(dev);
    OK(mlx_stream_thread_local_set(&copy,tls));
    mlx_stream ts=mlx_stream_new();
    OK(mlx_stream_from_thread_local(&ts,copy));
    mlx_array x=in(r,0);
    RUN(mlx_add(&y,x,x,ts));
    release(x);
    OK(mlx_stream_free(ts));
    OK(mlx_stream_thread_local_free(copy));
    OK(mlx_stream_thread_local_free(tls));
    OK(mlx_device_free(dev));
}

static int key_order(const void *a,const void *b){ return strcmp(*(char *const*)a,*(char *const*)b); }

// Device, stream, memory, vector and CUDA exports: one text of every answer that does not depend on the program's history.
// FORM: runtime_text seeds=0 rank=0..0 param=-
static void f_runtime_text(const row *r) {
    char out[2048]; int n=0;
#define PUT(...) n+=snprintf(out+n,sizeof out-(size_t)n,__VA_ARGS__)
    mlx_device gpu=mlx_device_new_type(MLX_GPU,0),cpu=mlx_device_new_type(MLX_CPU,0);
    mlx_string t=mlx_string_new();
    OK(mlx_device_tostring(&t,gpu)); PUT("%s;",mlx_string_data(t));
    OK(mlx_device_tostring(&t,cpu)); PUT("%s;",mlx_string_data(t));
    OK(mlx_stream_tostring(&t,s)); PUT("%.23s;",mlx_string_data(t));
    int idx=-1; OK(mlx_stream_get_index(&idx,s)); PUT("%d;",idx>=0);
    mlx_stream u=mlx_stream_new_thread_unsafe(gpu); mlx_device ud=mlx_device_new();
    OK(mlx_stream_get_device(&ud,u)); PUT("%d;",mlx_device_equal(ud,gpu));
    mlx_stream_thread_local tls=mlx_stream_thread_local_new(gpu);
    OK(mlx_synchronize_thread_local(tls)); OK(mlx_stream_thread_local_free(tls));
    mlx_device_info info=mlx_device_info_new(); OK(mlx_device_info_get(&info,gpu));
    mlx_vector_string keys=mlx_vector_string_new(); OK(mlx_device_info_get_keys(&keys,info));
    char *names[16]; size_t nk=mlx_vector_string_size(keys);
    for(size_t i=0;i<nk&&i<16;i++) OK(mlx_vector_string_get(&names[i],keys,i));
    qsort(names,nk,sizeof names[0],key_order);
    for(size_t i=0;i<nk;i++) PUT("%s,",names[i]);
    size_t v=0; OK(mlx_device_info_get_size(&v,info,"memory_size")); PUT("%zu;",v);
    OK(mlx_device_info_get_size(&v,info,"resource_limit")); PUT("%zu;",v);
    char *none;
    mlx_set_error_handler(ignore_error,NULL,NULL);
    PUT("%d;",mlx_vector_string_get(&none,keys,nk)!=0);
    mlx_set_error_handler(report_error,NULL,NULL);
    OK(mlx_vector_string_free(keys)); OK(mlx_device_info_free(info));
    size_t before=0,old=0,now=0;
    OK(mlx_get_memory_limit(&before)); OK(mlx_set_memory_limit(&old,before)); OK(mlx_get_memory_limit(&now)); PUT("%d;",before==old&&now==before);
    mlx_array a=mlx_array_new_int(3),b=mlx_array_new_int(4);
    mlx_vector_array va=mlx_vector_array_new_data((mlx_array[]){a,b},2),vb=mlx_vector_array_new_value(b);
    OK(mlx_vector_array_set(&vb,va)); PUT("%zu;",mlx_vector_array_size(vb));
    OK(mlx_get_array_buffer_size(&v,vb)); PUT("%d;",v>0);
    OK(mlx_vector_array_free(va)); OK(mlx_vector_array_free(vb)); release(a); release(b);
    bool cuda=true; OK(mlx_cuda_is_available(&cuda)); PUT("%d;",cuda);
    mlx_vector_string archs=mlx_vector_string_new(); OK(mlx_cuda_get_arch_list(&archs)); PUT("%zu;",mlx_vector_string_size(archs)); OK(mlx_vector_string_free(archs));
    mlx_fast_cuda_kernel_config c=mlx_fast_cuda_kernel_config_new();
    PUT("%d",mlx_fast_cuda_kernel_config_set_grid(c,1,1,1)|mlx_fast_cuda_kernel_config_set_thread_group(c,1,1,1)|
        mlx_fast_cuda_kernel_config_set_init_value(c,0)|mlx_fast_cuda_kernel_config_set_verbose(c,false)|
        mlx_fast_cuda_kernel_config_add_output_arg(c,(int[]){1},1,MLX_FLOAT32)|mlx_fast_cuda_kernel_config_add_template_arg_int(c,"a",1)|
        mlx_fast_cuda_kernel_config_add_template_arg_bool(c,"b",true)|mlx_fast_cuda_kernel_config_add_template_arg_dtype(c,"c",MLX_FLOAT32));
    mlx_vector_array res=mlx_vector_array_new(),none_in=mlx_vector_array_new();
    mlx_vector_string ns=mlx_vector_string_new();
    mlx_set_error_handler(ignore_error,NULL,NULL);
    mlx_fast_cuda_kernel k=mlx_fast_cuda_kernel_new("k",ns,ns,"","",true,0);
    PUT("%d%d;",k.ctx!=NULL,mlx_fast_cuda_kernel_apply(&res,k,none_in,c,s)!=0);
    mlx_set_error_handler(report_error,NULL,NULL);
    mlx_fast_cuda_kernel_free(k); mlx_fast_cuda_kernel_config_free(c);
    OK(mlx_vector_array_free(res)); OK(mlx_vector_array_free(none_in)); OK(mlx_vector_string_free(ns)); OK(mlx_string_free(t));
#undef PUT
    emit_bytes(r->id,(const uint8_t*)out,(size_t)n);
}

// Stock refuses later work on the cleared thread's streams; QS keeps one stream per device.
struct clear_job { mlx_array x, out; int rc; };

static void *clear_worker(void *arg) {
    struct clear_job *j=arg;
    mlx_device dev=mlx_device_new_type(MLX_GPU,0);
    mlx_stream_thread_local tls=mlx_stream_thread_local_new(dev);
    mlx_stream ts=mlx_stream_new();
    j->out=mlx_array_new();
    j->rc=mlx_stream_from_thread_local(&ts,tls)||mlx_add(&j->out,j->x,j->x,ts)||mlx_array_eval(j->out)
        ||mlx_stream_free(ts)||mlx_stream_thread_local_free(tls)||mlx_device_free(dev)||mlx_clear_streams();
    return NULL;
}

// FORM: clear_streams seeds=1 rank=1..6 param=-
static void f_clear_streams(const row *r) {
    struct clear_job j={in(r,0),{0},0};
    pthread_t t;
    if(pthread_create(&t,NULL,clear_worker,&j)) exit(2);
    pthread_join(t,NULL);
    if(j.rc){fprintf(stderr,"clear_streams worker failed\n"); exit(2);}
    RUN(mlx_copy(&y,j.out,s));
    release(j.out); release(j.x);
}

struct tls_job { mlx_array x, out; int op; int rc; };

static void *tls_worker(void *arg) {
    struct tls_job *j=arg;
    mlx_device dev=mlx_device_new_type(MLX_GPU,0);
    mlx_stream_thread_local tls=mlx_stream_thread_local_new(dev);
    mlx_stream ts=mlx_stream_new();
    j->out=mlx_array_new();
    j->rc=mlx_stream_from_thread_local(&ts,tls)
        ||(j->op==0?mlx_add(&j->out,j->x,j->x,ts):mlx_multiply(&j->out,j->x,j->x,ts))
        ||mlx_array_eval(j->out)
        ||mlx_stream_free(ts)||mlx_stream_thread_local_free(tls)||mlx_device_free(dev);
    return NULL;
}

// FORM: thread_local_two_threads seeds=1 rank=1..6 param=-
static void f_thread_local_two_threads(const row *r) {
    mlx_array x=in(r,0);
    struct tls_job jobs[2]={{x,{0},0,0},{x,{0},1,0}};
    pthread_t t[2];
    for(int i=0;i<2;i++) if(pthread_create(&t[i],NULL,tls_worker,&jobs[i])) exit(2);
    for(int i=0;i<2;i++) pthread_join(t[i],NULL);
    for(int i=0;i<2;i++) if(jobs[i].rc){fprintf(stderr,"thread %d failed\n",i); exit(2);}
    mlx_vector_array v=mlx_vector_array_new_data((mlx_array[]){jobs[0].out,jobs[1].out},2);
    RUN(mlx_concatenate_axis(&y,v,0,s));
    OK(mlx_vector_array_free(v));
    release(jobs[0].out); release(jobs[1].out); release(x);
}

// FORM: device seeds=0 rank=0..0 param=-
static void f_device(const row *r) {
    mlx_device dev=mlx_device_new_type(MLX_GPU,0);
    int index;
    bool available;
    mlx_device_type type;
    OK(mlx_device_get_index(&index,dev));
    OK(mlx_device_get_type(&type,dev));
    OK(mlx_metal_is_available(&available));
    emit_ints(r->id,(int32_t[]){index,type,available},3);
    OK(mlx_device_free(dev));
}

// FORM: nax seeds=0 rank=0..0 param=-
static void f_nax(const row *r) {
    bool nax=false;
    OK(mlx_metal_is_nax_available(&nax));
    emit_ints(r->id,(int32_t[]){nax},1);
}

typedef struct { int calls; char msg[512]; } capture_err_payload;

static void noop_capture_dtor(void *data) { (void)data; }

static void record_capture_err(const char *msg, void *data) {
    capture_err_payload *p=(capture_err_payload *)data;
    ++p->calls;
    if (msg) {
        // mlx-c's _mlx_error appends " at <file>:<line>" to the C++ exception string.
        const char *at=strstr(msg," at ");
        size_t n=at ? (size_t)(at-msg) : strlen(msg);
        if (n>=sizeof(p->msg)) n=sizeof(p->msg)-1;
        memcpy(p->msg,msg,n);
        p->msg[n]='\0';
    }
}

// FORM: metal_capture seeds=0 rank=0..0 param=-
static void f_metal_capture(const row *r) {
    capture_err_payload p_empty={0}, p_file={0};
    OK(mlx_metal_set_metallib_path(""));
    mlx_set_error_handler(record_capture_err,&p_empty,noop_capture_dtor);
    int rc_empty=mlx_metal_start_capture("");
    if (rc_empty==0) OK(mlx_metal_stop_capture());
    mlx_set_error_handler(record_capture_err,&p_file,noop_capture_dtor);
    int rc_file=mlx_metal_start_capture("/tmp/qs_parity_no_capture.gputrace");
    mlx_set_error_handler(report_error,NULL,NULL);
    OK(mlx_metal_stop_capture());
    size_t n1=strlen(p_empty.msg), n2=strlen(p_file.msg);
    unsigned char buf[4+512+1+512+1];
    buf[0]=(unsigned char)(rc_empty!=0);
    buf[1]=(unsigned char)p_empty.calls;
    buf[2]=(unsigned char)(rc_file!=0);
    buf[3]=(unsigned char)p_file.calls;
    memcpy(buf+4,p_empty.msg,n1+1);
    memcpy(buf+4+n1+1,p_file.msg,n2+1);
    int total=(int)(4+n1+1+n2+1);
    mlx_array a=mlx_array_new_data(buf,(int[]){total},1,MLX_UINT8);
    emit(r->id,a);
    release(a);
}

// mlx_set_*_limit returns the previous limit: set L1 (returns the default), set L2 (returns L1),
// restore (returns L2). Both providers run on one device, so the defaults compare too.
// FORM: limits seeds=0 rank=0..0 param=-
static void f_limits(const row *r) {
    const size_t l1=1<<20,l2=2<<20;
    size_t cache0,cache1,cache2,mem0,mem1,mem2,wired0,wired1,wired2;
    OK(mlx_set_cache_limit(&cache0,l1)); OK(mlx_set_cache_limit(&cache1,l2)); OK(mlx_set_cache_limit(&cache2,cache0));
    OK(mlx_set_memory_limit(&mem0,l1)); OK(mlx_set_memory_limit(&mem1,l2)); OK(mlx_set_memory_limit(&mem2,mem0));
    OK(mlx_set_wired_limit(&wired0,l1)); OK(mlx_set_wired_limit(&wired1,l2)); OK(mlx_set_wired_limit(&wired2,wired0));
    emit_ints(r->id,(int32_t[]){cache1==l1,cache2==l2,mem1==l1,mem2==l2,wired1==l1,wired2==l2,
                                (int32_t)(cache0>>32),(int32_t)cache0,(int32_t)(mem0>>32),(int32_t)mem0,
                                (int32_t)(wired0>>32),(int32_t)wired0},12);
}

typedef struct { int calls,destroyed; } handler_payload;

static void count_payload(const char *msg,void *data) { (void)msg; ++((handler_payload *)data)->calls; }

static void destroy_payload(void *data) { ++((handler_payload *)data)->destroyed; }

// Install a handler with a payload and destructor, raise an error both providers report (a bitwise
// op on floats), then put the reporting handler back, which must destroy the payload. The subject
// is the handler: the return code belongs to the refusal rows (#546).
// FORM: error_handler seeds=1 rank=1..6 param=-
static void f_error_handler(const row *r) {
    static handler_payload payload;
    mlx_array x=in(r,0),out=mlx_array_new();
    mlx_set_error_handler(count_payload,&payload,destroy_payload);
    (void)mlx_bitwise_and(&out,x,x,s);
    mlx_set_error_handler(report_error,NULL,NULL);
    emit_ints(r->id,(int32_t[]){payload.calls,payload.destroyed},2);
    release(x); release(out);
}

// FORM: custom_kernel seeds=0 rank=1..1 param=-
static void f_custom_kernel(const row *r) {
    mlx_array x=mlx_array_new_data((float[]){1,2},(int[]){2},1,MLX_FLOAT32);
    mlx_vector_array inputs=mlx_vector_array_new_value(x),outputs=mlx_vector_array_new();
    mlx_vector_string in=mlx_vector_string_new_data((const char*[]){"src"},1);
    mlx_vector_string out=mlx_vector_string_new_data((const char*[]){"dst"},1);
    mlx_fast_metal_kernel kernel=mlx_fast_metal_kernel_new("qs_check",in,out,
        "uint i=thread_position_in_grid.x; dst[i]=T(src[i]+K);","",true,false);
    mlx_fast_metal_kernel_config cfg=mlx_fast_metal_kernel_config_new();
    OK(mlx_fast_metal_kernel_config_add_output_arg(cfg,(int[]){2},1,MLX_FLOAT32));
    OK(mlx_fast_metal_kernel_config_add_template_arg_bool(cfg,"flag",true));
    OK(mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg,"T",MLX_FLOAT32));
    OK(mlx_fast_metal_kernel_config_add_template_arg_int(cfg,"K",3));
    OK(mlx_fast_metal_kernel_config_set_grid(cfg,2,1,1));
    OK(mlx_fast_metal_kernel_config_set_thread_group(cfg,2,1,1));
    OK(mlx_fast_metal_kernel_config_set_init_value(cfg,0));
    OK(mlx_fast_metal_kernel_config_set_verbose(cfg,false));
    OK(mlx_fast_metal_kernel_apply(&outputs,kernel,inputs,cfg,s));
    RUN(mlx_vector_array_get(&y,outputs,0));
    mlx_fast_metal_kernel_config_free(cfg);mlx_fast_metal_kernel_free(kernel);
    OK(mlx_vector_string_free(in));OK(mlx_vector_string_free(out));
    OK(mlx_vector_array_free(inputs));OK(mlx_vector_array_free(outputs));
    release(x);
}

// The init value of a custom kernel's output, for values that the output dtype cannot hold too. Each value runs with a grid
// of one thread, which writes element 1 only, and with an empty grid. The dtype and shape cells name the output. Emits the
// bytes of all outputs.
// FORM: custom_init_value seeds=0 rank=1..1 param=-
static void f_custom_init_value(const row *r) {
    const float values[]={NAN,-NAN,__builtin_nansf("0x201234"),-INFINITY,-3.7f,-0.0f,0.4f,300.5f,1e10f};
    const int n_values=sizeof values/sizeof values[0];
    note_input(r,r->dt);
    mlx_array x=mlx_array_new_data((float[]){1},(int[]){1},1,MLX_FLOAT32);
    mlx_vector_array inputs=mlx_vector_array_new_value(x);
    mlx_vector_string in=mlx_vector_string_new_data((const char*[]){"src"},1);
    mlx_vector_string out=mlx_vector_string_new_data((const char*[]){"dst"},1);
    mlx_fast_metal_kernel kernel=mlx_fast_metal_kernel_new("qs_init_value",in,out,
        "dst[thread_position_in_grid.x+1]=T(src[0]);","",true,false);
    unsigned char *bytes=malloc((size_t)2*n_values*r->dims[0]*8);
    int n=0;
    for(int i=0;i<2*n_values;i++) {
        mlx_vector_array outputs=mlx_vector_array_new();
        mlx_array got=mlx_array_new();
        mlx_fast_metal_kernel_config cfg=mlx_fast_metal_kernel_config_new();
        OK(mlx_fast_metal_kernel_config_add_output_arg(cfg,r->dims,1,r->dt));
        OK(mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg,"T",r->dt));
        OK(mlx_fast_metal_kernel_config_set_grid(cfg,i%2==0,1,1));
        OK(mlx_fast_metal_kernel_config_set_thread_group(cfg,1,1,1));
        OK(mlx_fast_metal_kernel_config_set_init_value(cfg,values[i/2]));
        OK(mlx_fast_metal_kernel_apply(&outputs,kernel,inputs,cfg,s));
        OK(mlx_vector_array_get(&got,outputs,0));
        OK(mlx_array_eval(got));
        int size=(int)mlx_array_nbytes(got);
        memcpy(bytes+n,mlx_array_data_uint8(got),size);
        n+=size;
        mlx_fast_metal_kernel_config_free(cfg);
        release(got);
        OK(mlx_vector_array_free(outputs));
    }
    mlx_array all=mlx_array_new_data(bytes,&n,1,MLX_UINT8);
    emit(r->id,all);
    release(all);
    free(bytes);
    mlx_fast_metal_kernel_free(kernel);
    OK(mlx_vector_string_free(in));OK(mlx_vector_string_free(out));
    OK(mlx_vector_array_free(inputs));
    release(x);
}

// Custom Metal kernel with complex64 output and no init_value (#1703).
// FORM: custom_complex64 seeds=0 rank=1..1 param=-
static void f_custom_complex64(const row *r) {
    note_input(r,r->dt);
    float src_vals[8]={-2.5f,-1.0f,-0.0f,0.0f,0.5f,1.25f,3.0f,7.5f};
    mlx_array x=mlx_array_new_data(src_vals,(int[]){8},1,MLX_FLOAT32);
    mlx_vector_array inputs=mlx_vector_array_new_value(x),outputs=mlx_vector_array_new();
    mlx_vector_string in=mlx_vector_string_new_data((const char*[]){"src"},1);
    mlx_vector_string out=mlx_vector_string_new_data((const char*[]){"dst"},1);
    mlx_fast_metal_kernel kernel=mlx_fast_metal_kernel_new("qs_c64_noinit",in,out,
        "uint i=thread_position_in_grid.x; dst[i]=complex64_t(src[i],-src[i]);","",true,false);
    mlx_fast_metal_kernel_config cfg=mlx_fast_metal_kernel_config_new();
    OK(mlx_fast_metal_kernel_config_add_output_arg(cfg,r->dims,1,r->dt));
    OK(mlx_fast_metal_kernel_config_set_grid(cfg,r->dims[0],1,1));
    OK(mlx_fast_metal_kernel_config_set_thread_group(cfg,r->dims[0],1,1));
    OK(mlx_fast_metal_kernel_apply(&outputs,kernel,inputs,cfg,s));
    RUN(mlx_vector_array_get(&y,outputs,0));
    mlx_fast_metal_kernel_config_free(cfg);mlx_fast_metal_kernel_free(kernel);
    OK(mlx_vector_string_free(in));OK(mlx_vector_string_free(out));
    OK(mlx_vector_array_free(inputs));OK(mlx_vector_array_free(outputs));
    release(x);
}

// FORM: custom_bf16_precise_exp seeds=0 rank=1..1 param=-
static void f_custom_bf16_precise_exp(const row *r) {
    uint16_t raw[]={0xC000,0xBF80,0xBF00,0x0000,0x3F00,0x3F80,0x4000,0x4080}; // -2,-1,-0.5,0,0.5,1,2,4
    mlx_array x=mlx_array_new_data(raw,(int[]){8},1,MLX_BFLOAT16);
    mlx_vector_array inputs=mlx_vector_array_new_value(x),outputs=mlx_vector_array_new();
    mlx_vector_string in=mlx_vector_string_new_data((const char*[]){"src"},1);
    mlx_vector_string out=mlx_vector_string_new_data((const char*[]){"dst"},1);
    mlx_fast_metal_kernel kernel=mlx_fast_metal_kernel_new("qs_1060_precise_exp",in,out,
        "uint i=thread_position_in_grid.x; bfloat16_t v=src[i]; "
        "bfloat16_t pe=metal::precise::exp(-v); auto fe=metal::fast::exp(v); "
        "dst[i]=(i<4u)?(v/(bfloat16_t(1.0f)+pe)):bfloat16_t(fe);","",true,false);
    mlx_fast_metal_kernel_config cfg=mlx_fast_metal_kernel_config_new();
    OK(mlx_fast_metal_kernel_config_add_output_arg(cfg,(int[]){8},1,MLX_BFLOAT16));
    OK(mlx_fast_metal_kernel_config_set_grid(cfg,8,1,1));
    OK(mlx_fast_metal_kernel_config_set_thread_group(cfg,8,1,1));
    OK(mlx_fast_metal_kernel_apply(&outputs,kernel,inputs,cfg,s));
    RUN(mlx_vector_array_get(&y,outputs,0));
    mlx_fast_metal_kernel_config_free(cfg);mlx_fast_metal_kernel_free(kernel);
    OK(mlx_vector_string_free(in));OK(mlx_vector_string_free(out));
    OK(mlx_vector_array_free(inputs));OK(mlx_vector_array_free(outputs));
    release(x);
}

// FORM: custom_bf16_math seeds=0 rank=1..1 param=-
static void f_custom_bf16_math(const row *r) {
    uint16_t raw[]={0x3F80,0x4000,0xBF80,0x4040}; // 1,2,-1,3
    mlx_array x=mlx_array_new_data(raw,(int[]){4},1,MLX_BFLOAT16);
    mlx_vector_array inputs=mlx_vector_array_new_value(x),outputs=mlx_vector_array_new();
    mlx_vector_string in=mlx_vector_string_new_data((const char*[]){"src"},1);
    mlx_vector_string out=mlx_vector_string_new_data((const char*[]){"dst"},1);
    mlx_fast_metal_kernel kernel=mlx_fast_metal_kernel_new("qs_1060_bf16_math",in,out,
        "uint i=thread_position_in_grid.x; bfloat16_t v=src[i]; "
        "bfloat16_t m=metal::atan2(v,bfloat16_t(1.0f))+metal::fmod(v,bfloat16_t(2.0f))"
        "+metal::sinh(v)+metal::rint(v); "
        "complex64_t z=complex64_t(float(m),1.0f)*complex64_t(1.0f,-1.0f); "
        "dst[i]=bfloat16_t(z.real);","",true,false);
    mlx_fast_metal_kernel_config cfg=mlx_fast_metal_kernel_config_new();
    OK(mlx_fast_metal_kernel_config_add_output_arg(cfg,(int[]){4},1,MLX_BFLOAT16));
    OK(mlx_fast_metal_kernel_config_set_grid(cfg,4,1,1));
    OK(mlx_fast_metal_kernel_config_set_thread_group(cfg,4,1,1));
    OK(mlx_fast_metal_kernel_apply(&outputs,kernel,inputs,cfg,s));
    RUN(mlx_vector_array_get(&y,outputs,0));
    mlx_fast_metal_kernel_config_free(cfg);mlx_fast_metal_kernel_free(kernel);
    OK(mlx_vector_string_free(in));OK(mlx_vector_string_free(out));
    OK(mlx_vector_array_free(inputs));OK(mlx_vector_array_free(outputs));
    release(x);
}

// Unqualified fp32 exp and log in a custom kernel over hashed inputs. Stock compiles custom kernels
// through the JIT with mathMode Safe and the SDK's default fp32 functions (Fast), not with its AOT
// -fno-fast-math, so this row pins which stock compile path the custom-kernel binding mirrors.
// FORM: custom_kernel_exp seeds=1 rank=1..1 param=-
static void f_custom_kernel_exp(const row *r) {
    note_input(r,r->dt);
    mlx_array x=make_with(r->dt,r->dims,1,r->seeds[0],signed_value);
    mlx_vector_array inputs=mlx_vector_array_new_value(x),outputs=mlx_vector_array_new();
    mlx_vector_string in=mlx_vector_string_new_data((const char*[]){"src"},1);
    mlx_vector_string out=mlx_vector_string_new_data((const char*[]){"dst"},1);
    mlx_fast_metal_kernel kernel=mlx_fast_metal_kernel_new("qs_check_exp",in,out,
        "uint i=thread_position_in_grid.x; dst[i]=exp(src[i])+log(1.0f+src[i]*src[i]);","",true,false);
    mlx_fast_metal_kernel_config cfg=mlx_fast_metal_kernel_config_new();
    OK(mlx_fast_metal_kernel_config_add_output_arg(cfg,r->dims,1,MLX_FLOAT32));
    OK(mlx_fast_metal_kernel_config_set_grid(cfg,r->dims[0],1,1));
    OK(mlx_fast_metal_kernel_config_set_thread_group(cfg,64,1,1));
    OK(mlx_fast_metal_kernel_config_set_verbose(cfg,false));
    OK(mlx_fast_metal_kernel_apply(&outputs,kernel,inputs,cfg,s));
    RUN(mlx_vector_array_get(&y,outputs,0));
    mlx_fast_metal_kernel_config_free(cfg);mlx_fast_metal_kernel_free(kernel);
    OK(mlx_vector_string_free(in));OK(mlx_vector_string_free(out));
    OK(mlx_vector_array_free(inputs));OK(mlx_vector_array_free(outputs));
    release(x);
}
