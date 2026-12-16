// Exercise the public backend ABI against deterministic host memory.
#include "quicksilver_backend.h"
#include <assert.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <stdint.h>
extern int qs_backend_plugin_init(const QsBackendVTable **, uint32_t *);
static unsigned calls, starts;
unsigned gfx_ver=110501;
static unsigned char pool[1<<20] __attribute__((aligned(4096)));
static size_t cursor;
long kfd_init(void) {return 0;}
long kfd_queue_start(void) {++starts;return 0;}
void kfd_fini(void) {}
void *kfd_alloc(size_t n,unsigned flags) {
    (void)flags;
    if(n>sizeof(pool)-cursor)return NULL;
    void *p=pool+cursor;cursor+=(n+4095)&~4095UL;return p;
}
long kfd_dispatch(void *desc,void *args,unsigned grid,unsigned block,unsigned lds) {
    assert(desc && grid==256 && block==256 && !lds);
    struct copy {void *dst,*src;uint32_t n;} a;
    memcpy(&a,args,sizeof a);
    assert(a.n==4);
    memcpy(a.dst,a.src,a.n*4);
    ++calls;
    return 0;
}
int main(void){
    const QsBackendVTable *v;uint32_t abi;
    assert(!qs_backend_plugin_init(&v,&abi));
    assert(abi==QS_BACKEND_ABI_VERSION && v->struct_size==sizeof(*v));
    assert(v->kind==(GFX==1151?4:3));
    QsBackendDeviceInfo info;void *dev,*s,*cmd,*enc,*ev;
    assert(!v->device_init_default(&info,&dev));
    assert(info.backend==v->kind && info.warp_size==32);
    assert(!v->stream_create(dev,&s));
    QsBackendRawBuffer src,dst;
    assert(!v->buffer_alloc(dev,16,0,&src) && !v->buffer_alloc(dev,16,0,&dst));
    unsigned vals[4]={1,2,3,4}, result[4]={0},n=4;
    assert(v->copy_h2d(s,src.raw,1,(void*)vals,16));
    assert(!v->copy_h2d(s,src.raw,0,(void*)vals,16));
    char blob[260]={0};blob[8]=24;blob[17]=1;
    QsBackendCompiledKernel k;
    assert(v->kernel_compile(dev,QS_LANG_HSACO,blob,sizeof blob,"bad",0,&k));
    assert(!v->kernel_compile(dev,QS_LANG_PLASM,blob,sizeof blob,"k_copy_f32",0,&k));
    assert(!v->event_create(dev,&ev));
    v->event_signal_cpu(ev,1);
    assert(!v->cmd_begin(s,0,&cmd));
    assert(!v->cmd_wait_event(cmd,ev,1));
    assert(!v->cmd_begin_compute(cmd,&enc));
    v->enc_set_kernel(enc,k.raw);
    v->enc_set_buffer(enc,dst.raw,0,0);
    v->enc_set_buffer(enc,src.raw,0,1);
    v->enc_set_bytes(enc,&n,sizeof n,2);
    v->enc_launch_blocks(enc,1,1,1,256,1,1);
    v->enc_launch_threads(enc,256,1,1,256,1,1);
    v->enc_end(enc);
    v->buffer_release(src.raw);v->kernel_release(k.raw);
    assert(!v->cmd_signal_event(cmd,ev,2));
    assert(!calls && !starts);
    QsBackendTiming t;
    assert(!v->cmd_commit_and_wait(cmd,&t));
    assert(starts==(GFX==1151));
    assert(calls==2 && v->event_value(ev)==2 && t.end_s>=t.start_s);
    assert(!v->copy_d2h(s,(void*)result,16,dst.raw,0));
    assert(!memcmp(vals,result,16));
    v->cmd_release(cmd);v->event_release(ev);v->buffer_release(dst.raw);
    v->stream_release(s);v->device_release(dev);
    puts("PASS Plasm ABI and command encoding");
}
