// CPU stand-in for the two dispatches in probe.c. No GPU ISA executes here.
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

unsigned gfx_ver=110501;
long kfd_init(void) { return 0; }
long kfd_queue_start(void) { return 0; }
void kfd_fini(void) {}
void *kfd_alloc(size_t n, unsigned flags) {
    (void)flags;
    return calloc(1,n);
}

long kfd_dispatch(void *desc, void *args, unsigned grid, unsigned block, unsigned lds) {
    static unsigned step;
    if(!desc || block!=256 || lds) return -1;
    if(grid==256 || step++ % 2 == 0) {
        struct {float *dst, *src; uint32_t words;} copy;
        memcpy(&copy,args,sizeof copy);
        if(copy.words!=grid*4 || (grid!=256 && grid!=512 && grid!=2048)) return -1;
        memcpy(copy.dst,copy.src,copy.words*sizeof(float));
    } else {
        struct {float *dst, *expert, *gate;} add;
        memcpy(&add,args,sizeof add);
        if(grid!=2048 && grid!=8192) return -1;
        for(unsigned i=0;i<grid;i++) {
            float weight=1.0f/(1.0f+expf(-add.gate[4*(i/2048)]));
            add.dst[i]=fmaf(weight,add.expert[i],add.dst[i]);
        }
        const char *fault=getenv("QS_PROBE_FAULT");
        if(fault && grid==8192 && !strcmp(fault,"nan")) add.dst[grid-1]=NAN;
        if(fault && grid==2048 && !strcmp(fault,"overrun")) add.dst[grid]=0;
        if(fault && grid==8192 && !strcmp(fault,"stride")) add.dst[2048]+=0.125f;
    }
    return 0;
}
