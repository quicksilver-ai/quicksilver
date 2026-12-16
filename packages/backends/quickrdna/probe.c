// Load the real plugin and optionally dispatch the pinned copy kernel.
#include "quicksilver_backend.h"
#include <assert.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(int argc, char **argv) {
    assert(argc==3 || argc==4);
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
    FILE *file=fopen(argv[3],"rb");
    assert(file && !fseek(file,0,SEEK_END));
    long len=ftell(file);
    assert(len>256 && len<1048576);
    rewind(file);
    char *bytes=malloc(len);
    assert(bytes && fread(bytes,1,len,file)==(size_t)len);
    fclose(file);
    QsBackendDeviceInfo info; void *d,*s,*cmd,*e;
    if(v->device_init_default(&info,&d)){fprintf(stderr,"%s\n",v->last_error());return 1;}
    assert(!v->stream_create(d,&s));
    QsBackendRawBuffer src,dst;
    QsBackendCompiledKernel kernel;
    assert(!v->kernel_compile(d,QS_LANG_PLASM,bytes,len,"k_copy_f32",0,&kernel));
    free(bytes);
    unsigned input[1024],output[1024]={0},n=1024;
    for(unsigned i=0;i<n;i++)input[i]=i+1;
    assert(!v->buffer_alloc(d,sizeof input,QS_MEM_HOST_PINNED,&src));
    assert(!v->buffer_alloc(d,sizeof input,QS_MEM_HOST_PINNED,&dst));
    assert(!v->copy_h2d(s,src.raw,0,(void*)input,sizeof input));
    assert(!v->cmd_begin(s,0,&cmd) && !v->cmd_begin_compute(cmd,&e));
    v->enc_set_kernel(e,kernel.raw);
    v->enc_set_buffer(e,dst.raw,0,0);
    v->enc_set_buffer(e,src.raw,0,1);
    v->enc_set_bytes(e,&n,4,2);
    v->enc_launch_blocks(e,1,1,1,256,1,1);
    v->enc_end(e);
    QsBackendTiming timing;
    assert(!v->cmd_commit_and_wait(cmd,&timing));
    assert(!v->copy_d2h(s,(void*)output,sizeof output,dst.raw,0));
    assert(!memcmp(input,output,sizeof output));
    v->cmd_release(cmd);v->kernel_release(kernel.raw);
    v->buffer_release(src.raw);v->buffer_release(dst.raw);
    v->stream_release(s);v->device_release(d);
    puts("PASS hardware copy");
    return dlclose(handle);
}
