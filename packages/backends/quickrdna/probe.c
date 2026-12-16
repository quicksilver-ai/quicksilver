// Load the real plugin and optionally dispatch the pinned copy and gated expert kernels.
#include "quicksilver_backend.h"
#include <assert.h>
#include <math.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static QsBackendCompiledKernel load(const QsBackendVTable *v, void *d,
                                    const char *path, const char *name) {
    FILE *file=fopen(path,"rb");
    assert(file && !fseek(file,0,SEEK_END));
    long len=ftell(file);
    assert(len>256 && len<1048576);
    rewind(file);
    char *bytes=malloc(len);
    assert(bytes && fread(bytes,1,len,file)==(size_t)len);
    fclose(file);
    QsBackendCompiledKernel kernel;
    assert(!v->kernel_compile(d,QS_LANG_PLASM,bytes,len,name,0,&kernel));
    free(bytes);
    return kernel;
}

// k_add_shexp operates on 2048 floats per token and reads one gate every 16 bytes.
static int check(const QsBackendVTable *v, void *d, void *s, unsigned batch,
                 QsBackendCompiledKernel copy, QsBackendCompiledKernel add) {
    unsigned n=batch ? batch*2048 : 1024; // batch zero checks the copy alone
    float input[8192], expert[8192], output[8192];
    float gates[16]={0,9,9,9, -2,9,9,9, 1,9,9,9, 4,9,9,9};
    for(unsigned i=0;i<8192;i++) {
        input[i]=((int)(i%113)-56)/16.0f;
        expert[i]=((int)(i%79)-39)/8.0f;
        output[i]=-999.0f;
    }
    QsBackendRawBuffer src,dst,shared,gate;
    assert(!v->buffer_alloc(d,sizeof input,QS_MEM_HOST_PINNED,&src));
    assert(!v->buffer_alloc(d,sizeof output,QS_MEM_HOST_PINNED,&dst));
    assert(!v->buffer_alloc(d,sizeof expert,QS_MEM_HOST_PINNED,&shared));
    assert(!v->buffer_alloc(d,sizeof gates,QS_MEM_HOST_PINNED,&gate));
    assert(!v->copy_h2d(s,src.raw,0,(void*)input,sizeof input));
    assert(!v->copy_h2d(s,dst.raw,0,(void*)output,sizeof output));
    assert(!v->copy_h2d(s,shared.raw,0,(void*)expert,sizeof expert));
    assert(!v->copy_h2d(s,gate.raw,0,(void*)gates,sizeof gates));
    void *cmd,*e,*event;
    assert(!v->event_create(d,&event));
    assert(!v->cmd_begin(s,0,&cmd) && !v->cmd_begin_compute(cmd,&e));
    v->enc_set_kernel(e,copy.raw);
    v->enc_set_buffer(e,dst.raw,0,0);
    v->enc_set_buffer(e,src.raw,0,1);
    v->enc_set_bytes(e,&n,4,2);
    v->enc_launch_blocks(e,n/1024,1,1,256,1,1);
    if(batch) {
        v->enc_barrier(e);
        v->enc_set_kernel(e,add.raw);
        v->enc_set_buffer(e,dst.raw,0,0);
        v->enc_set_buffer(e,shared.raw,0,1);
        v->enc_set_buffer(e,gate.raw,0,2);
        v->enc_launch_threads(e,n,1,1,256,1,1);
    }
    v->enc_end(e);
    assert(!v->cmd_signal_event(cmd,event,1));
    assert(v->event_value(event)==0);
    QsBackendTiming timing;
    assert(!v->cmd_commit_and_wait(cmd,&timing));
    assert(v->event_value(event)==1);
    assert(!v->copy_d2h(s,(void*)output,sizeof output,dst.raw,0));
    int bad=0;
    for(unsigned i=0;i<8192;i++) {
        double ref=i<n ? input[i]+expert[i]/(1.0+exp(-gates[4*(i/2048)])) : -999.0;
        if(!batch && i<n) ref=input[i];
        double tolerance=batch && i<n ? 0.00001 : 0;
        if(!isfinite(output[i]) || fabs(output[i]-ref)>tolerance) {
            fprintf(stderr,"batch %u index %u expected %.9g got %.9g\n",batch,i,ref,output[i]);
            bad=1;
            break;
        }
    }
    v->cmd_release(cmd);
    v->event_release(event);
    v->buffer_release(src.raw);
    v->buffer_release(dst.raw);
    v->buffer_release(shared.raw);
    v->buffer_release(gate.raw);
    return bad;
}

int main(int argc, char **argv) {
    assert(argc==3 || argc==5);
    void *handle=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);
    if(!handle){fprintf(stderr,"%s\n",dlerror());return 1;}
    QsBackendPluginInitFn init=(QsBackendPluginInitFn)dlsym(handle,"qs_backend_plugin_init");
    const QsBackendVTable *v;
    uint32_t abi;
    assert(init && !init(&v,&abi) && abi==QS_BACKEND_ABI_VERSION);
    assert(v->struct_size==sizeof(*v) && !strcmp(argv[2],v->name));
    assert(v->kind==(!strcmp(argv[2],"quickrdna35")?QS_BACKEND_RDNA35:QS_BACKEND_RDNA4_HSA));
    printf("Loaded %s ABI %u\n",v->name,abi);
    if(argc==3)return dlclose(handle);
    QsBackendDeviceInfo info;
    void *d,*s;
    if(v->device_init_default(&info,&d)){fprintf(stderr,"%s\n",v->last_error());return 1;}
    assert(!v->stream_create(d,&s));
    QsBackendCompiledKernel copy=load(v,d,argv[3],"k_copy_f32");
    QsBackendCompiledKernel add=load(v,d,argv[4],"k_add_shexp");
    int bad=check(v,d,s,0,copy,add) || check(v,d,s,1,copy,add) || check(v,d,s,4,copy,add);
    v->kernel_release(copy.raw);
    v->kernel_release(add.raw);
    v->stream_release(s);
    v->device_release(d);
    if(!bad) puts("PASS ordered copy and gated expert addition, batches 1 and 4");
    return dlclose(handle) || bad;
}
