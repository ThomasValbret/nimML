/* Optional OpenCL 1.2 backend. No OpenCL link dependency or SDK headers.
 * Commands finish before returning. Buffers retain the context and loader.
 * Queue use is serialized; callers must not concurrently close shared handles. */
#include "bridge.h"
#include "profiling.h"
#include "buffer_cache.h"
#include "decoder_kernel_cache.h"
#include "kernels.h"
#include <dlfcn.h>
#include <pthread.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int32_t I;
typedef uint32_t U;
typedef uint64_t UL;
typedef void *H;
typedef intptr_t Prop;
_Static_assert(sizeof(float)==4, "OpenCL FP32 requires four-byte float");
typedef struct Api {
  void *lib;
  I (*platforms)(U,H*,U*);
  I (*platform_info)(H,U,size_t,void*,size_t*);
  I (*devices)(H,UL,U,H*,U*);
  I (*device_info)(H,U,size_t,void*,size_t*);
  H (*context)(const Prop*,U,const H*,void (*)(const char*,const void*,size_t,void*),void*,I*);
  I (*release_context)(H);
  H (*queue)(H,H,UL,I*);
  I (*release_queue)(H);
  H (*program)(H,U,const char**,const size_t*,I*);
  I (*build)(H,U,const H*,const char*,void (*)(H,void*),void*);
  I (*build_info)(H,H,U,size_t,void*,size_t*);
  I (*release_program)(H);
  H (*kernel)(H,const char*,I*);
  I (*kernel_info)(H,H,U,size_t,void*,size_t*);
  I (*release_kernel)(H);
  H (*buffer)(H,UL,size_t,void*,I*);
  I (*release_buffer)(H);
  I (*arg)(H,U,size_t,const void*);
  I (*write)(H,H,U,size_t,size_t,const void*,U,const H*,H*);
  I (*read)(H,H,U,size_t,size_t,void*,U,const H*,H*);
  I (*run)(H,H,U,const size_t*,const size_t*,const size_t*,U,const H*,H*);
  I (*finish)(H);
  /* Event timestamps are profiling-only. Release may also be resolved
   * lazily by the private blocking finite-read path. */
  I (*event_profile)(H,U,size_t,void*,size_t*);
  I (*release_event)(H);
} Api;
enum { NML_CL_CACHE_SLOTS=128 };
typedef struct CacheEntry { H memory; size_t bytes; } CacheEntry;
struct nml_cl_context {
  Api api;
  pthread_mutex_t lock;
  H context, queue, program, kernels[6];
  H finite_group, finite_direct; /* lazily created, protected by queue mutex */
  H decoder_kernels[NML_CL_DECODER_KERNEL_SLOTS];
  nml_cl_decoder_kernel_stats decoder_stats;
  int cpu_test;
  size_t refs, used, limit;
  uint64_t max_alloc;
  int closed, tiled, profiling, finite_event_lookup;
  nml_cl_profile profile;
  CacheEntry cache[NML_CL_CACHE_SLOTS];
  size_t cached_bytes, cache_count, cache_limit;
  nml_cl_cache_stats cache_stats;
};
struct nml_cl_buffer { nml_cl_context *owner; H memory; size_t count; };

static int fail(char *err,size_t cap,int code,const char *fmt,...) {
  if (err && cap) { va_list ap; va_start(ap,fmt); vsnprintf(err,cap,fmt,ap); va_end(ap); }
  return code;
}
static int native(I rc,const char *op,char *err,size_t cap) {
  if (!rc) return 0;
  return fail(err,cap,(rc==-4 || rc==-5 || rc==-6)?NML_CL_MEMORY:NML_CL_RUNTIME,
              "%s failed (OpenCL %d)",op,(int)rc);
}
#include "profiling_impl.h"
#include "buffer_cache_impl.h"
#include "decoder_kernel_cache_impl.h"
static int load_api(Api *a,const char *path,char *err,size_t cap) {
  memset(a,0,sizeof(*a));
  if (path && *path) a->lib=dlopen(path,RTLD_NOW|RTLD_LOCAL);
  else {
    a->lib=dlopen("libOpenCL.so.1",RTLD_NOW|RTLD_LOCAL);
    if (!a->lib) a->lib=dlopen("libOpenCL.so",RTLD_NOW|RTLD_LOCAL);
  }
  if (!a->lib) return fail(err,cap,NML_CL_UNAVAILABLE,"OpenCL loader unavailable: %s",dlerror());
#define LOAD(field,name) do { \
  void *symbol=dlsym(a->lib,name); \
  if (!symbol) { dlclose(a->lib); a->lib=NULL; \
    return fail(err,cap,NML_CL_UNAVAILABLE,"OpenCL loader missing %s",name); } \
  _Static_assert(sizeof(a->field)==sizeof(symbol),"function pointer ABI"); \
  memcpy(&a->field,&symbol,sizeof(symbol)); \
} while(0)
  LOAD(platforms,"clGetPlatformIDs"); LOAD(platform_info,"clGetPlatformInfo");
  LOAD(devices,"clGetDeviceIDs"); LOAD(device_info,"clGetDeviceInfo");
  LOAD(context,"clCreateContext"); LOAD(release_context,"clReleaseContext");
  LOAD(queue,"clCreateCommandQueue"); LOAD(release_queue,"clReleaseCommandQueue");
  LOAD(program,"clCreateProgramWithSource"); LOAD(build,"clBuildProgram");
  LOAD(build_info,"clGetProgramBuildInfo"); LOAD(release_program,"clReleaseProgram");
  LOAD(kernel,"clCreateKernel"); LOAD(kernel_info,"clGetKernelWorkGroupInfo");
  LOAD(release_kernel,"clReleaseKernel"); LOAD(buffer,"clCreateBuffer");
  LOAD(release_buffer,"clReleaseMemObject"); LOAD(arg,"clSetKernelArg");
  LOAD(write,"clEnqueueWriteBuffer"); LOAD(read,"clEnqueueReadBuffer");
  LOAD(run,"clEnqueueNDRangeKernel"); LOAD(finish,"clFinish");
#undef LOAD
  return 0;
}
static int select_device(Api *a,int cpu_test,int index,H *dev,H *plat,int *total,
                         char *err,size_t cap) {
  U np=0; I rc=a->platforms(0,NULL,&np); *total=0; *dev=NULL; *plat=NULL;
  if (rc==-1001) return 0; /* CL_PLATFORM_NOT_FOUND_KHR */
  if (rc) return native(rc,"clGetPlatformIDs",err,cap);
  if (!np) return 0;
  if (np>4096) return fail(err,cap,NML_CL_RUNTIME,"Unreasonable OpenCL platform count");
  H *ps=calloc(np,sizeof(H));
  if (!ps) return fail(err,cap,NML_CL_MEMORY,"Platform allocation failed");
  rc=a->platforms(np,ps,NULL);
  int status=native(rc,"clGetPlatformIDs",err,cap);
  for (U pi=0; !status && pi<np; ++pi) {
    U nd=0; UL type=cpu_test ? 2 : 4; /* CPU / GPU, never ALL */
    rc=a->devices(ps[pi],type,0,NULL,&nd);
    if (rc==-1) continue; /* CL_DEVICE_NOT_FOUND */
    if (rc) { status=native(rc,"clGetDeviceIDs",err,cap); break; }
    if (!nd) continue;
    if (nd>4096 || nd>(U)(INT_MAX-*total)) {
      status=fail(err,cap,NML_CL_RUNTIME,"Unreasonable OpenCL device count"); break;
    }
    H *ds=calloc(nd,sizeof(H));
    if (!ds) { status=fail(err,cap,NML_CL_MEMORY,"Device allocation failed"); break; }
    rc=a->devices(ps[pi],type,nd,ds,NULL);
    status=native(rc,"clGetDeviceIDs",err,cap);
    if (!status && index>=*total && index-*total<(int)nd) {
      *dev=ds[index-*total]; *plat=ps[pi];
    }
    *total+=(int)nd; free(ds);
  }
  free(ps); return status;
}
static int info_string(Api *a,H obj,U key,int platform,char *out,char *err,size_t cap) {
  size_t bytes=0;
  I rc=platform ? a->platform_info(obj,key,0,NULL,&bytes) : a->device_info(obj,key,0,NULL,&bytes);
  if (rc) return native(rc,"OpenCL info length",err,cap);
  if (!bytes || bytes>65536) return fail(err,cap,NML_CL_RUNTIME,"Invalid OpenCL info length");
  char *text=calloc(bytes+1,1);
  if (!text) return fail(err,cap,NML_CL_MEMORY,"Info allocation failed");
  rc=platform ? a->platform_info(obj,key,bytes,text,NULL) : a->device_info(obj,key,bytes,text,NULL);
  if (!rc) snprintf(out,256,"%s",text);
  free(text); return native(rc,"OpenCL device info",err,cap);
}
static int device_info(Api *a,H dev,H platform,nml_cl_info *out,char *err,size_t cap) {
  memset(out,0,sizeof(*out)); int status;
  if ((status=info_string(a,dev,0x102B,0,out->name,err,cap))) return status;
  if ((status=info_string(a,dev,0x102C,0,out->vendor,err,cap))) return status;
  if ((status=info_string(a,platform,0x0902,1,out->platform,err,cap))) return status;
  if ((status=info_string(a,dev,0x102F,0,out->version,err,cap))) return status;
  UL kind=0;
  I rc=a->device_info(dev,0x1000,sizeof(kind),&kind,NULL);
  if (!rc) rc=a->device_info(dev,0x101F,sizeof(out->global_bytes),&out->global_bytes,NULL);
  if (!rc) rc=a->device_info(dev,0x1010,sizeof(out->max_alloc_bytes),&out->max_alloc_bytes,NULL);
  out->is_gpu=(kind & 4)!=0;
  return native(rc,"OpenCL device limits",err,cap);
}
int nml_cl_probe(const char *lib,int cpu_test,int index,nml_cl_info *info,int *total,
                 char *err,size_t cap) {
  if (!total || index < -1 || (index>=0 && !info) || (cpu_test!=0 && cpu_test!=1))
    return fail(err,cap,NML_CL_INVALID,"Invalid OpenCL probe arguments");
  *total=0; Api a; int status=load_api(&a,lib,err,cap); if (status) return status;
  H dev=NULL,platform=NULL;
  status=select_device(&a,cpu_test,index,&dev,&platform,total,err,cap);
  if (!status && index>=0) {
    if (!dev) status=fail(err,cap,NML_CL_UNAVAILABLE,"Requested OpenCL device not found");
    else status=device_info(&a,dev,platform,info,err,cap);
  }
  dlclose(a.lib); return status;
}
static void dispose(nml_cl_context *c) {
  (void)decoder_cache_clear(c);
  cache_clear(c);
  if (c->finite_group) c->api.release_kernel(c->finite_group);
  if (c->finite_direct) c->api.release_kernel(c->finite_direct);
  for (int i=0;i<6;++i) if (c->kernels[i]) c->api.release_kernel(c->kernels[i]);
  if (c->program) c->api.release_program(c->program);
  if (c->queue) c->api.release_queue(c->queue);
  if (c->context) c->api.release_context(c->context);
  if (c->api.lib) dlclose(c->api.lib);
  pthread_mutex_destroy(&c->lock); free(c);
}
static int open_context(const char *lib,int cpu_test,int index,size_t limit,int profiling,
                nml_cl_context **out,nml_cl_info *info,char *err,size_t cap) {
  if (!out || !info || index<0 || (cpu_test!=0 && cpu_test!=1))
    return fail(err,cap,NML_CL_INVALID,"Invalid OpenCL context arguments");
  *out=NULL;
  nml_cl_context *c=calloc(1,sizeof(*c));
  if (!c) return fail(err,cap,NML_CL_MEMORY,"Context allocation failed");
  if (pthread_mutex_init(&c->lock,NULL)) { free(c); return fail(err,cap,NML_CL_RUNTIME,"Mutex initialization failed"); }
  int status=load_api(&c->api,lib,err,cap); H dev=NULL,platform=NULL; int total;
  if (status) goto failed;
  if (profiling && (status=load_profile_api(c,err,cap))) goto failed;
  status=select_device(&c->api,cpu_test,index,&dev,&platform,&total,err,cap);
  if (status) goto failed;
  if (!dev) { status=fail(err,cap,NML_CL_UNAVAILABLE,"No matching OpenCL %s device (index %d)",cpu_test?"CPU test":"GPU",index); goto failed; }
  status=device_info(&c->api,dev,platform,info,err,cap); if (status) goto failed;
  U available=0,compiler=0;
  I rc=c->api.device_info(dev,0x1027,sizeof(available),&available,NULL);
  if (!rc) rc=c->api.device_info(dev,0x1028,sizeof(compiler),&compiler,NULL);
  if (rc) { status=native(rc,"OpenCL availability",err,cap); goto failed; }
  if (!available || !compiler) { status=fail(err,cap,NML_CL_UNAVAILABLE,"Device or OpenCL source compiler unavailable"); goto failed; }
  if (profiling) {
    size_t resolution=0;
    rc=c->api.device_info(dev,0x1025,sizeof(resolution),&resolution,NULL);
    if (rc || !resolution) { status=native(rc?rc:-30,"OpenCL profiling timer resolution",err,cap); goto failed; }
    c->profile.timer_resolution_ns=(uint64_t)resolution;
    c->profiling=1;
  }
  Prop properties[]={0x1084,(Prop)platform,0};
  c->context=c->api.context(properties,1,&dev,NULL,NULL,&rc);
  if (rc || !c->context) { status=native(rc?rc:-34,"clCreateContext",err,cap); goto failed; }
  c->queue=c->api.queue(c->context,dev,profiling?2:0,&rc); /* CL_QUEUE_PROFILING_ENABLE */
  if (rc || !c->queue) { status=native(rc?rc:-36,"clCreateCommandQueue",err,cap); goto failed; }
  const char *source=nml_cl_source; size_t length=sizeof(nml_cl_source)-1;
  c->program=c->api.program(c->context,1,&source,&length,&rc);
  if (rc || !c->program) { status=native(rc?rc:-44,"clCreateProgramWithSource",err,cap); goto failed; }
  rc=c->api.build(c->program,1,&dev,"-cl-std=CL1.2",NULL,NULL);
  if (rc) {
    size_t bytes=0; c->api.build_info(c->program,dev,0x1183,0,NULL,&bytes);
    char *log=(bytes && bytes<=1024*1024) ? calloc(bytes+1,1) : NULL;
    if (log) c->api.build_info(c->program,dev,0x1183,bytes,log,NULL);
    status=fail(err,cap,NML_CL_RUNTIME,"OpenCL kernel build failed (%d): %s",(int)rc,log?log:"log unavailable");
    free(log); goto failed;
  }
  const char *names[]={"elementwise","bias_rows","zero_buffer","matmul_plain","matmul_tile8","train_ops"};
  for (int i=0;i<6;++i) {
    c->kernels[i]=c->api.kernel(c->program,names[i],&rc);
    if (rc || !c->kernels[i]) { status=native(rc?rc:-48,"clCreateKernel",err,cap); goto failed; }
  }
  size_t workgroup=0, sizes[3]={0,0,0};
  if (!c->api.kernel_info(c->kernels[4],dev,0x11B0,sizeof(workgroup),&workgroup,NULL) &&
      !c->api.device_info(dev,0x1005,sizeof(sizes),sizes,NULL) &&
      workgroup>=64 && sizes[0]>=8 && sizes[1]>=8) c->tiled=1;
  c->cpu_test=cpu_test;
  c->refs=1; c->limit=limit; c->max_alloc=info->max_alloc_bytes; *out=c; return 0;
failed:
  dispose(c); return status;
}
int nml_cl_open(const char *lib,int cpu_test,int index,size_t limit,nml_cl_context **out,
                nml_cl_info *info,char *err,size_t cap) {
  return open_context(lib,cpu_test,index,limit,0,out,info,err,cap);
}
int nml_cl_open_profiled(const char *lib,int cpu_test,int index,size_t limit,nml_cl_context **out,
                         nml_cl_info *info,char *err,size_t cap) {
  return open_context(lib,cpu_test,index,limit,1,out,info,err,cap);
}
static int live(nml_cl_context *c,char *err,size_t cap) {
  return c->closed ? fail(err,cap,NML_CL_INVALID,"OpenCL context is closed") : 0;
}
int nml_cl_decoder_kernel_cache_set(nml_cl_context *c,int enabled,char *err,size_t cap) {
  if (!c || (enabled!=0 && enabled!=1))
    return fail(err,cap,NML_CL_INVALID,"Invalid decoder kernel cache setting");
  pthread_mutex_lock(&c->lock);
  int status=live(c,err,cap);
  if (!status) {
    if (enabled && c->cpu_test) {
      c->decoder_stats.enabled=1;
      if (c->cache_stats.blocked) c->decoder_stats.blocked=1;
    } else {
      c->decoder_stats.enabled=0;
      status=native(decoder_cache_clear(c),"clReleaseKernel(decoder cache)",err,cap);
    }
  }
  pthread_mutex_unlock(&c->lock); return status;
}
int nml_cl_decoder_kernel_cache_get(nml_cl_context *c,nml_cl_decoder_kernel_stats *out,
                                   char *err,size_t cap) {
  if (!c || !out) return fail(err,cap,NML_CL_INVALID,"Invalid decoder kernel cache snapshot");
  pthread_mutex_lock(&c->lock);
  int status=live(c,err,cap);
  if (!status) *out=c->decoder_stats;
  pthread_mutex_unlock(&c->lock); return status;
}
int nml_cl_close(nml_cl_context *c,char *err,size_t cap) {
  if (!c) return 0;
  pthread_mutex_lock(&c->lock); I rc=0;
  if (!c->closed) {
    c->closed=1; rc=c->api.finish(c->queue);
    if (rc) cache_block(c);
    else { I dropped=cache_clear(c); if (dropped) rc=dropped; }
    c->cache_limit=0;
    I dropped=decoder_cache_clear(c);
    if (!rc && dropped) rc=dropped;
    c->decoder_stats.enabled=0;
  }
  pthread_mutex_unlock(&c->lock); return native(rc,"OpenCL context close",err,cap);
}
void nml_cl_release(nml_cl_context *c) {
  if (!c) return;
  nml_cl_close(c,NULL,0); pthread_mutex_lock(&c->lock);
  int last=(--c->refs==0); pthread_mutex_unlock(&c->lock);
  if (last) dispose(c);
}
int nml_cl_sync(nml_cl_context *c,char *err,size_t cap) {
  if (!c) return fail(err,cap,NML_CL_INVALID,"Nil OpenCL context");
  pthread_mutex_lock(&c->lock); int status=live(c,err,cap);
  if (!status) {
    I rc=c->api.finish(c->queue);
    if (rc) cache_block(c);
    status=native(rc,"clFinish",err,cap);
  }
  pthread_mutex_unlock(&c->lock); return status;
}
size_t nml_cl_used(nml_cl_context *c) {
  if (!c) return 0;
  pthread_mutex_lock(&c->lock); size_t used=c->used; pthread_mutex_unlock(&c->lock); return used;
}
/* Caller holds context lock. The initial context or input buffer retains c. */
static int allocate_raw(nml_cl_context *c,size_t count,nml_cl_buffer **out,char *err,size_t cap) {
  *out=NULL;
  if (count>SIZE_MAX/sizeof(float)) return fail(err,cap,NML_CL_MEMORY,"Device byte size overflow");
  size_t bytes=count*sizeof(float);
  if (bytes>c->max_alloc || bytes>SIZE_MAX-c->used ||
      (c->limit && (c->used>c->limit || bytes>c->limit-c->used)))
    return fail(err,cap,NML_CL_MEMORY,"OpenCL allocation exceeds device or context budget");
  nml_cl_buffer *b=calloc(1,sizeof(*b));
  if (!b) return fail(err,cap,NML_CL_MEMORY,"Buffer metadata allocation failed");
  if (bytes) {
    I rc=0;
    b->memory=cache_take(c,bytes);
    if (!b->memory) {
      rc=cache_make_room(c,bytes);
      if (!rc) b->memory=cache_create(c,bytes,&rc);
      if (rc || !b->memory) {
        free(b); return native(rc?rc:-4,"OpenCL buffer allocation/cache eviction",err,cap);
      }
    }
  }
  b->owner=c; b->count=count; c->used+=bytes; ++c->refs; *out=b;
  cache_peak(c);
  return 0;
}
static int allocate(nml_cl_context *c,size_t count,nml_cl_buffer **out,char *err,size_t cap) {
  int status=allocate_raw(c,count,out,err,cap);
  if (c->profiling) {
    if (status) profile_add(c,&c->profile.allocation_failures,1);
    else if (count) {
      profile_add(c,&c->profile.allocations,1);
      profile_add(c,&c->profile.allocated_bytes,(uint64_t)(count*sizeof(float)));
      profile_add(c,&c->profile.live_buffers,1);
      if ((uint64_t)c->used>c->profile.peak_bytes) c->profile.peak_bytes=(uint64_t)c->used;
    }
  }
  return status;
}
static void free_locked(nml_cl_buffer *b) {
  nml_cl_context *c=b->owner;
  size_t bytes=b->count*sizeof(float);
  c->used-=bytes;
  if (b->memory) cache_put(c,b->memory,bytes);
  if (c->profiling && b->count) {
    profile_add(c,&c->profile.frees,1);
    --c->profile.live_buffers;
  }
  --c->refs; free(b);
}
void nml_cl_buffer_release(nml_cl_buffer *b) {
  if (!b) return;
  nml_cl_context *c=b->owner; pthread_mutex_lock(&c->lock);
  free_locked(b); int last=(c->refs==0); pthread_mutex_unlock(&c->lock);
  if (last) dispose(c);
}
int nml_cl_upload(nml_cl_context *c,const float *src,size_t count,nml_cl_buffer **out,char *err,size_t cap) {
  if (!out) return fail(err,cap,NML_CL_INVALID,"Nil output handle");
  *out=NULL;
  if (!c || (count && !src)) return fail(err,cap,NML_CL_INVALID,"Invalid upload arguments");
  pthread_mutex_lock(&c->lock); int status=live(c,err,cap); nml_cl_buffer *b=NULL;
  if (!status) status=allocate(c,count,&b,err,cap);
  if (!status && count) {
    H event=NULL;
    I rc=c->api.write(c->queue,b->memory,1,0,count*sizeof(float),src,0,NULL,c->profiling?&event:NULL);
    profile_command(c,&c->profile.uploads,rc,event,count*sizeof(float));
    if (rc) cache_block(c);
    status=native(rc,"clEnqueueWriteBuffer",err,cap);
  }
  if (status && b) free_locked(b); else *out=b;
  pthread_mutex_unlock(&c->lock); return status;
}
int nml_cl_download(nml_cl_buffer *b,float *dst,size_t count,char *err,size_t cap) {
  if (!b || b->count!=count || (count && !dst)) return fail(err,cap,NML_CL_INVALID,"Invalid download arguments");
  nml_cl_context *c=b->owner; pthread_mutex_lock(&c->lock); int status=live(c,err,cap);
  if (!status && count) {
    H event=NULL;
    I rc=c->api.read(c->queue,b->memory,1,0,count*sizeof(float),dst,0,NULL,c->profiling?&event:NULL);
    profile_command(c,&c->profile.downloads,rc,event,count*sizeof(float));
    if (rc) cache_block(c);
    status=native(rc,"clEnqueueReadBuffer",err,cap);
  }
  pthread_mutex_unlock(&c->lock); return status;
}
static int execute(nml_cl_context *c,H kernel,U dim,const size_t *global,const size_t *local,char *err,size_t cap) {
  H event=NULL;
  I rc=c->api.run(c->queue,kernel,dim,NULL,global,local,0,NULL,c->profiling?&event:NULL);
  if (!rc) rc=c->api.finish(c->queue);
  profile_command(c,&c->profile.kernels,rc,event,0);
  if (rc) cache_block(c);
  return native(rc,"OpenCL kernel execution",err,cap);
}
#define ARG(kernel,index,value) do { if (!rc) rc=c->api.arg(kernel,index,sizeof(value),&(value)); } while(0)
int nml_cl_elementwise(nml_cl_buffer *a,nml_cl_buffer *b,int op,nml_cl_buffer **out,char *err,size_t cap) {
  if (!out) return fail(err,cap,NML_CL_INVALID,"Nil output handle");
  *out=NULL;
  if (!a || op<0 || op>2 || (op<2 && (!b || b->owner!=a->owner || b->count!=a->count)))
    return fail(err,cap,NML_CL_INVALID,"Incompatible OpenCL operands");
  if (op==2) b=a;
  nml_cl_context *c=a->owner; pthread_mutex_lock(&c->lock);
  int status=live(c,err,cap); nml_cl_buffer *result=NULL;
  if (!status) status=allocate(c,a->count,&result,err,cap);
  if (!status && a->count) {
    H kernel=c->kernels[0]; UL count=a->count; I operation=op,rc=0;
    ARG(kernel,0,a->memory); ARG(kernel,1,b->memory); ARG(kernel,2,result->memory);
    ARG(kernel,3,count); ARG(kernel,4,operation);
    status=native(rc,"clSetKernelArg(elementwise)",err,cap);
    if (!status) { size_t global=a->count; status=execute(c,kernel,1,&global,NULL,err,cap); }
  }
  if (status && result) free_locked(result); else *out=result;
  pthread_mutex_unlock(&c->lock); return status;
}
static int product(int x,int y,size_t *out) {
  if (x<0 || y<0 || (x && (size_t)y>SIZE_MAX/(size_t)x)) return 0;
  *out=(size_t)x*(size_t)y; return 1;
}
int nml_cl_matmul(nml_cl_buffer *a,nml_cl_buffer *b,int rows,int inner,int cols,nml_cl_buffer **out,char *err,size_t cap) {
  if (!out) return fail(err,cap,NML_CL_INVALID,"Nil output handle");
  *out=NULL; size_t ac,bc,oc;
  if (!a || !b || a->owner!=b->owner || !product(rows,inner,&ac) ||
      !product(inner,cols,&bc) || !product(rows,cols,&oc) || a->count!=ac || b->count!=bc)
    return fail(err,cap,NML_CL_INVALID,"Invalid OpenCL matrix geometry or context");
  nml_cl_context *c=a->owner; pthread_mutex_lock(&c->lock);
  int status=live(c,err,cap); nml_cl_buffer *result=NULL;
  if (!status) status=allocate(c,oc,&result,err,cap);
  if (!status && oc) {
    I rc=0;
    if (!inner) {
      H kernel=c->kernels[2]; UL count=oc;
      ARG(kernel,0,result->memory); ARG(kernel,1,count);
      status=native(rc,"clSetKernelArg(zero)",err,cap);
      if (!status) status=execute(c,kernel,1,&oc,NULL,err,cap);
    } else {
      int tiled=c->tiled && rows>=8 && cols>=8;
      H kernel=c->kernels[tiled?4:3]; I m=rows,k=inner,n=cols;
      ARG(kernel,0,a->memory); ARG(kernel,1,b->memory); ARG(kernel,2,result->memory);
      ARG(kernel,3,m); ARG(kernel,4,k); ARG(kernel,5,n);
      status=native(rc,"clSetKernelArg(matmul)",err,cap);
      size_t global[2]={(size_t)cols,(size_t)rows},local[2]={8,8};
      if (tiled) { global[0]=(global[0]+7)/8*8; global[1]=(global[1]+7)/8*8; }
      if (!status) status=execute(c,kernel,2,global,tiled?local:NULL,err,cap);
    }
  }
  if (status && result) free_locked(result); else *out=result;
  pthread_mutex_unlock(&c->lock); return status;
}
int nml_cl_bias(nml_cl_buffer *a,nml_cl_buffer *b,int width,int relu,char *err,size_t cap) {
  if (!a || !b || a->owner!=b->owner || width<0 || b->count!=(size_t)width ||
      (width ? a->count%(size_t)width!=0 : a->count!=0))
    return fail(err,cap,NML_CL_INVALID,"Invalid OpenCL bias geometry or context");
  nml_cl_context *c=a->owner; pthread_mutex_lock(&c->lock); int status=live(c,err,cap);
  if (!status && a->count) {
    H kernel=c->kernels[1]; UL count=a->count; I n=width,r=(relu!=0),rc=0;
    ARG(kernel,0,a->memory); ARG(kernel,1,b->memory); ARG(kernel,2,count);
    ARG(kernel,3,n); ARG(kernel,4,r);
    status=native(rc,"clSetKernelArg(bias)",err,cap);
    if (!status) { size_t global=a->count; status=execute(c,kernel,1,&global,NULL,err,cap); }
  }
  pthread_mutex_unlock(&c->lock); return status;
}
#include "training_impl.h"
#undef ARG
