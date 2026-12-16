// SPDX-License-Identifier: Apache-2.0
// Quicksilver ABI v1 over the single process-global Plasm PM4 queue.
#define _POSIX_C_SOURCE 200809L
#include "quicksilver_backend.h"
#include <glob.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if GFX == 1151
#define NAME "quickrdna35"
#define KIND QS_BACKEND_RDNA35
#define TARGET 110501
extern long kfd_queue_start(void);
extern unsigned gfx_ver;
static int started;
#elif GFX == 1201
#define NAME "quickrdna4"
#define KIND QS_BACKEND_RDNA4_HSA
#define TARGET 120001
#else
#error Unsupported Plasm ISA
#endif

extern long kfd_init(void);
extern void kfd_fini(void);
extern void *kfd_alloc(size_t, unsigned);
extern long kfd_dispatch(void *, void *, unsigned, unsigned, unsigned);

static _Thread_local const char *error_text;
static int fail(const char *s) { error_text=s; return -1; }
static const char *last_error(void) { return error_text ? error_text : ""; }
static pthread_mutex_t queue=PTHREAD_MUTEX_INITIALIZER;
static int active;
static void *args_page;
static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return t.tv_sec + t.tv_nsec*1e-9;
}
#ifndef QS_KFD_TEST
static int present(void) {
    glob_t list={0};
    int found=0;
    if(getenv("PLASM_KFD_NODE") || getenv("PLASM_RENDER_NODE")) return 0;
    if(!glob("/sys/class/kfd/kfd/topology/nodes/*/properties",0,NULL,&list)) {
        for(size_t i=0;i<list.gl_pathc;i++) {
            FILE *f=fopen(list.gl_pathv[i],"r");
            if(!f) continue;
            char line[256]; unsigned id;
            while(fgets(line,sizeof line,f))
                if(sscanf(line,"gfx_target_version %u",&id)==1 && id==TARGET) found=1;
            fclose(f);
        }
    }
    globfree(&list);
    return found;
}
#endif

// KFD has a bump allocator and no per-allocation free. Reuse mapped pages.
typedef struct Buffer {
    struct Buffer *next;
    void *ptr;
    size_t capacity,len;
    unsigned flags,refs;
} Buffer;
static Buffer *buffers;
static const unsigned coherent=0xa6000002u, executable=0xe6000002u;
static Buffer *allocate(size_t n,unsigned flags) {
    if(!n || n>1ULL<<40) return NULL;
    pthread_mutex_lock(&queue);
    Buffer *b=buffers;
    while(b && (b->refs || b->flags!=flags || b->capacity<n)) b=b->next;
    if(!b) {
        b=calloc(1,sizeof *b);
        if(b) {
            b->capacity=(n+4095)&~(size_t)4095;
            b->ptr=kfd_alloc(b->capacity,flags);
            if(!b->ptr) { free(b); b=NULL; }
            else { b->flags=flags; b->next=buffers; buffers=b; }
        }
    }
    if(b) { b->len=n; b->refs=1; }
    pthread_mutex_unlock(&queue);
    return b;
}
static void *retain(void *raw) {
    Buffer *b=raw;
    pthread_mutex_lock(&queue);
    ++b->refs;
    pthread_mutex_unlock(&queue);
    return b;
}
static void release(void *raw) {
    if(!raw) return;
    pthread_mutex_lock(&queue);
    --((Buffer*)raw)->refs;
    pthread_mutex_unlock(&queue);
}
static int init(QsBackendDeviceInfo *info,void **out) {
    if(!info || !out) return fail("invalid output");
#ifndef QS_KFD_TEST
    if(!present()) return fail("matching KFD topology node required");
#endif
    pthread_mutex_lock(&queue);
    int rc=0;
    if(active) rc=fail("Plasm requires one device per process");
    else if(kfd_init()!=0) rc=fail("kfd_init failed");
    else {
        args_page=kfd_alloc(4096,coherent);
        if(!args_page) rc=fail("kernarg allocation failed");
#if GFX == 1151
        else if(gfx_ver!=TARGET) rc=fail("Plasm selected a different GPU");
#endif
        if(rc) kfd_fini();
        else {
            active=1;
            *out=&active;
            *info=(QsBackendDeviceInfo){.backend=KIND,.name=NAME,.warp_size=32,
                .shared_mem_per_block_bytes=65536,.max_threads_per_block=1024,
                .max_buffer_bytes=1ULL<<40,.has_unified_memory=GFX==1151,
                .matrix_accel=GFX==1201?QS_ACCEL_AMD_RDNA4_WMMA:QS_ACCEL_NONE};
        }
    }
    pthread_mutex_unlock(&queue);
    return rc;
}
static void close_device(void *d) {
    (void)d;
    pthread_mutex_lock(&queue);
    if(active==1) {
        kfd_fini();
        while(buffers) { Buffer *next=buffers->next;free(buffers);buffers=next; }
        active=-1; // KFD retains global VA state until process exit.
    }
    pthread_mutex_unlock(&queue);
}
static int stream(void *d,void **out) { *out=d; return 0; }
static void stream_release(void *s) { (void)s; } // streams share the device queue
static int alloc_buf(void *d,size_t n,uint8_t domain,QsBackendRawBuffer *out) {
    (void)d;
    if(domain>QS_MEM_HOST_PINNED) return fail("invalid domain");
    Buffer *b=allocate(n,coherent);
    if(!b) return fail("GTT allocation failed");
    *out=(QsBackendRawBuffer){b,b->ptr,n,QS_MEM_HOST_PINNED};
    return 0;
}
static int wrap(void *d,void *p,size_t n,void **out) {
    (void)d;
    pthread_mutex_lock(&queue);
    for(Buffer *b=buffers;b;b=b->next) if(b->ptr==p && b->refs && n==b->len && b->flags==coherent){
        ++b->refs;*out=b;pthread_mutex_unlock(&queue);return 0;
    }
    pthread_mutex_unlock(&queue);
    return fail("only Plasm GTT mappings support zero-copy");
}
static int upload(void *s,void *raw,size_t off,const uint8_t *p,size_t n) {
    (void)s; Buffer *b=raw;
    if(off>b->len || n>b->len-off) return fail("upload bounds");
    pthread_mutex_lock(&queue);
    memmove((char*)b->ptr+off,p,n);
    pthread_mutex_unlock(&queue);return 0;
}
static int download(void *s,uint8_t *p,size_t n,void *raw,size_t off) {
    (void)s; Buffer *b=raw;
    if(off>b->len || n>b->len-off) return fail("download bounds");
    pthread_mutex_lock(&queue);
    memmove(p,(char*)b->ptr+off,n);
    pthread_mutex_unlock(&queue);return 0;
}
static uint32_t word(const void *p) { uint32_t x;memcpy(&x,p,4);return x; }
static int compile(void *d,uint8_t lang,const char *src,size_t len,const char *fn,int32_t math,QsBackendCompiledKernel *out) {
    (void)d;(void)fn;(void)math;
    if(lang!=QS_LANG_PLASM || !src || len<260 || len%4 || word(src+16)!=256 ||
       word(src+20) || word(src+4) || word(src)>65536 || word(src+8)>4096)
        return fail("expected target-specific Plasm kernel blob");
    Buffer *b=allocate(len,executable);
    if(!b) return fail("code allocation failed");
    memcpy(b->ptr,src,len);
    *out=(QsBackendCompiledKernel){b,1024,32};return 0;
}

typedef struct { atomic_uint refs; atomic_uint_fast64_t value; } Event;
static int event_create(void *d,void **out) {
    (void)d; Event *e=calloc(1,sizeof *e);
    if(!e)return fail("event allocation failed");
    atomic_init(&e->refs,1);atomic_init(&e->value,0);*out=e;return 0;
}
static void drop_event(void *raw) {
    Event *e=raw;
    if(atomic_fetch_sub(&e->refs,1)==1)free(e);
}
static uint64_t value(void *raw) {return atomic_load(&((Event*)raw)->value);}
static void signal_cpu(void *raw,uint64_t n) {
    Event *e=raw;uint_fast64_t prev=atomic_load(&e->value);
    while(prev<n && !atomic_compare_exchange_weak(&e->value,&prev,n)) {}
}
enum { SLOTS=64, MAX_ARGS=4096 };
typedef struct { Buffer *buf; size_t off,size; void *bytes; } Arg;
typedef struct Op {
    struct Op *next;
    Event *event;
    uint64_t tick;
    int signal;
    Buffer *kernel,*held[SLOTS];
    unsigned grid,block,lds;
    unsigned char args[MAX_ARGS];
} Op;
typedef struct {
    Op *first,**tail;
    Buffer *kernel;
    Arg slot[SLOTS];
    size_t shared[SLOTS];
    int bad,done;
    QsBackendTiming timing;
} Cmd;
static int begin(void *s,int unretained,void **out) {
    (void)s;(void)unretained;
    Cmd *c=calloc(1,sizeof *c);
    if(!c)return fail("command allocation failed");
    c->tail=&c->first;*out=c;return 0;
}
static Op *append(Cmd *c) {
    Op *o=calloc(1,sizeof *o);
    if(!o || c->done){free(o);c->bad=1;return NULL;}
    *c->tail=o;c->tail=&o->next;return o;
}
static int event_op(Cmd *c,Event *e,uint64_t n,int signal) {
    Op *o=append(c);
    if(!o)return fail("event encoding failed");
    atomic_fetch_add(&e->refs,1);o->event=e;o->tick=n;o->signal=signal;return 0;
}
static int wait_event(void *c,void *e,uint64_t n){return event_op(c,e,n,0);}
static int signal_event(void *c,void *e,uint64_t n){return event_op(c,e,n,1);}
static int compute(void *c,void **enc){*enc=c;return 0;}
static void set_kernel(void *raw,void *k) {
    Cmd *c=raw;release(c->kernel);c->kernel=retain(k);
}
static void clear(Arg *a) {release(a->buf);free(a->bytes);*a=(Arg){0};}
static void set_buffer(void *raw,void *b,size_t off,uint32_t slot) {
    Cmd *c=raw;
    if(slot>=SLOTS || !b || off>=((Buffer*)b)->len){c->bad=1;return;}
    clear(&c->slot[slot]);c->slot[slot]=(Arg){retain(b),off,8,NULL};
}
static void set_bytes(void *raw,const void *p,size_t n,uint32_t slot) {
    Cmd *c=raw;
    if(slot>=SLOTS || !p || !n || n>MAX_ARGS){c->bad=1;return;}
    Arg *a=&c->slot[slot];clear(a);
    a->bytes=malloc(n);
    if(!a->bytes){c->bad=1;return;}
    memcpy(a->bytes,p,n);a->size=n;
}
static void set_shared(void *raw,size_t n,uint32_t slot) {
    Cmd *c=raw;
    if(slot>=SLOTS || n>65536)c->bad=1;else c->shared[slot]=n;
}
static void threads(void *raw,uint32_t x,uint32_t y,uint32_t z,uint32_t bx,uint32_t by,uint32_t bz) {
    Cmd *c=raw;
    if(!c->kernel || !x || !bx || bx>1024 || y!=1 || z!=1 || by!=1 || bz!=1){c->bad=1;return;}
    Op *o=append(c);if(!o)return;
    o->kernel=retain(c->kernel);o->grid=x;o->block=bx;
    size_t len=word((char*)c->kernel->ptr+8),pos=0;
    o->lds=word(c->kernel->ptr);
    for(unsigned i=0;i<SLOTS;i++){
        Arg *a=&c->slot[i];o->lds+=c->shared[i];
        if(o->lds>65536){c->bad=1;return;}
        if(!a->size)continue;
        unsigned align=a->size%8==0?8:a->size%4==0?4:a->size%2==0?2:1;
        pos=(pos+align-1)&~(size_t)(align-1);
        if(pos+a->size>len){c->bad=1;return;}
        if(a->buf){
            o->held[i]=retain(a->buf);
            uintptr_t p=(uintptr_t)a->buf->ptr+a->off;
            memcpy(o->args+pos,&p,8);
        }else memcpy(o->args+pos,a->bytes,a->size);
        pos+=a->size;
    }
    if(pos<len && len-pos>=8)c->bad=1;
}
static void blocks(void *raw,uint32_t x,uint32_t y,uint32_t z,uint32_t bx,uint32_t by,uint32_t bz) {
    if(!bx || x>UINT32_MAX/bx){((Cmd*)raw)->bad=1;return;}
    threads(raw,x*bx,y,z,bx,by,bz);
}
static void barrier(void *c){(void)c;} // kfd_dispatch fences every launch
static void end(void *raw){
    Cmd *c=raw;
    release(c->kernel);c->kernel=NULL;
    for(unsigned i=0;i<SLOTS;i++)clear(&c->slot[i]);
    memset(c->shared,0,sizeof c->shared);
}
static int commit(void *raw){
    Cmd *c=raw;
    if(c->bad || c->done)return fail("invalid command, arguments or launch dimensions");
    c->done=1;c->timing.start_s=now();
    for(Op *o=c->first;o;o=o->next){
        if(o->event){
            if(o->signal)signal_cpu(o->event,o->tick);
            else if(value(o->event)<o->tick){c->bad=1;return fail("unmet event dependency");}
        }else{
            pthread_mutex_lock(&queue);
#if GFX == 1151
            // Strix Halo needs large model allocations before queue creation.
            if(!started) started=kfd_queue_start()==0 ? 1 : -1;
            if(started<0){
                pthread_mutex_unlock(&queue);
                c->bad=1;
                return fail("gfx1151 queue startup failed");
            }
#endif
            memcpy(args_page,o->args,MAX_ARGS);
            long result=kfd_dispatch(o->kernel->ptr,args_page,o->grid,o->block,o->lds);
            pthread_mutex_unlock(&queue);
            if(result){c->bad=1;return fail("Plasm dispatch failed");}
        }
    }
    c->timing.end_s=now();return 0;
}
static int wait_cmd(void *raw,QsBackendTiming *t){
    Cmd *c=raw;
    if(!c->done || c->bad)return fail("command incomplete");
    if(t)*t=c->timing;
    return 0;
}
static int commit_wait(void *c,QsBackendTiming *t){return commit(c)?-1:wait_cmd(c,t);}
static void drop_cmd(void *raw){
    Cmd *c=raw;end(c);
    while(c->first){
        Op *o=c->first;c->first=o->next;
        if(o->event)drop_event(o->event);
        release(o->kernel);
        for(unsigned i=0;i<SLOTS;i++)release(o->held[i]);
        free(o);
    }
    free(c);
}
static const QsBackendVTable backend={
    sizeof(QsBackendVTable),KIND,NAME,"0.1.0",
    init,close_device,stream,stream_release,
    alloc_buf,wrap,retain,release,upload,download,compile,release,
    event_create,drop_event,value,signal_cpu,
    begin,wait_event,signal_event,compute,set_kernel,set_buffer,set_bytes,set_shared,
    barrier,blocks,threads,end,commit,wait_cmd,commit_wait,drop_cmd,
    NULL,NULL,NULL,last_error
};
int qs_backend_plugin_init(const QsBackendVTable **v,uint32_t *abi){
    if(!v || !abi)return -1;
    *v=&backend;*abi=QS_BACKEND_ABI_VERSION;return 0;
}
