// Records the names of the Metal kernels this process dispatches. Loaded by sweep.py on stock MLX and on Quicksilver alike.
//   clang -dynamiclib -fobjc-arc -O1 -framework Metal -framework Foundation -o kernel-trace.dylib kernel-trace.m
#import <Metal/Metal.h>
#import <objc/runtime.h>
#include <pthread.h>

static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static NSMapTable<id, NSString*>* names;  // pipeline -> kernel name
static NSMutableOrderedSet<NSString*>* seen;
static __thread const void* bound;

static void name(id pipeline, NSString* n) {
  if (!pipeline) return;
  pthread_mutex_lock(&lock);
  [names setObject:n ?: @"?" forKey:pipeline];
  pthread_mutex_unlock(&lock);
}
static void used(void) {
  pthread_mutex_lock(&lock);
  if (bound) [seen addObject:[names objectForKey:(__bridge id)bound] ?: @"?"];
  pthread_mutex_unlock(&lock);
}

static id (*fn1)(id, SEL, id, NSError**);
static id pipeline1(id s, SEL c, id<MTLFunction> f, NSError** e) { id p = fn1(s, c, f, e); name(p, f.name); return p; }
static id (*fn2)(id, SEL, id, NSUInteger, void*, NSError**);
static id pipeline2(id s, SEL c, id<MTLFunction> f, NSUInteger o, void* r, NSError** e) {
  id p = fn2(s, c, f, o, r, e); name(p, f.name); return p;
}
static id (*fn3)(id, SEL, id, NSUInteger, void*, NSError**);
static id pipeline3(id s, SEL c, MTLComputePipelineDescriptor* d, NSUInteger o, void* r, NSError** e) {
  id p = fn3(s, c, d, o, r, e); name(p, d.computeFunction.name); return p;
}
static void (*bind_)(id, SEL, id);
static void bind(id s, SEL c, id p) { bound = (__bridge const void*)p; bind_(s, c, p); }
static void (*threads_)(id, SEL, MTLSize, MTLSize);
static void threads(id s, SEL c, MTLSize a, MTLSize b) { used(); threads_(s, c, a, b); }
static void (*groups_)(id, SEL, MTLSize, MTLSize);
static void groups(id s, SEL c, MTLSize a, MTLSize b) { used(); groups_(s, c, a, b); }

static int hook(Class c, SEL s, IMP new, void* old) {
  Method m = class_getInstanceMethod(c, s);
  if (!m) return 1;
  *(IMP*)old = method_getImplementation(m);
  class_replaceMethod(c, s, new, method_getTypeEncoding(m));
  return 0;
}

// Call before the library makes its first pipeline. Returns the number of methods that could not be hooked.
int kernel_trace_start(void) {
  @autoreleasepool {
    names = [NSMapTable mapTableWithKeyOptions:NSPointerFunctionsStrongMemory | NSPointerFunctionsObjectPointerPersonality
                                  valueOptions:NSPointerFunctionsStrongMemory];
    seen = [NSMutableOrderedSet new];
    id<MTLDevice> d = MTLCreateSystemDefaultDevice();
    if (!d) return -1;
    id<MTLCommandBuffer> cb = [[d newCommandQueue] commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    Class dc = object_getClass(d), ec = object_getClass(e);
    [e endEncoding];
    return hook(dc, @selector(newComputePipelineStateWithFunction:error:), (IMP)pipeline1, &fn1) +
        hook(dc, @selector(newComputePipelineStateWithFunction:options:reflection:error:), (IMP)pipeline2, &fn2) +
        hook(dc, @selector(newComputePipelineStateWithDescriptor:options:reflection:error:), (IMP)pipeline3, &fn3) +
        hook(ec, @selector(setComputePipelineState:), (IMP)bind, &bind_) +
        hook(ec, @selector(dispatchThreads:threadsPerThreadgroup:), (IMP)threads, &threads_) +
        hook(ec, @selector(dispatchThreadgroups:threadsPerThreadgroup:), (IMP)groups, &groups_);
  }
}

// Kernel names since the last call, in order of first use, separated by spaces.
const char* kernel_trace_take(void) {
  static __thread char* out;
  @autoreleasepool {
    pthread_mutex_lock(&lock);
    free(out);
    out = strdup([[seen array] componentsJoinedByString:@" "].UTF8String);
    [seen removeAllObjects];
    pthread_mutex_unlock(&lock);
    return out;
  }
}
