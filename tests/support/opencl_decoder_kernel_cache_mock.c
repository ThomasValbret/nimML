/* Non-computing kernel-cache ICD. Every tracked dispatch must have
 * received ALL arguments since its previous enqueue. */
#define clCreateKernel base_create
#define clReleaseKernel base_release
#define clSetKernelArg base_arg
#define clEnqueueNDRangeKernel base_run
#define clFinish base_finish
#include "opencl_mock.c"
#undef clCreateKernel
#undef clReleaseKernel
#undef clSetKernelArg
#undef clEnqueueNDRangeKernel
#undef clFinish

typedef struct {
  char name[64];
  unsigned args, mask;
} KernelState;
static int creates,releases,runs;
int nml_mock_kernel_creates(void) { return creates; }
int nml_mock_kernel_releases(void) { return releases; }
int nml_mock_kernel_runs(void) { return runs; }
static unsigned arity(const char *name) {
  if(!strcmp(name,"decoder_residual_projection")) return 8;
  if(!strcmp(name,"decoder_small_gemm4")) return 6;
  if(!strcmp(name,"decoder_prefill_gemm8") || !strcmp(name,"decoder_prefill_gemm4")) return 7;
  if(!strcmp(name,"decoder_rms_affine")) return 6;
  if(!strcmp(name,"attention_fused_forward") || !strcmp(name,"attention_prefill_scores") ||
     !strcmp(name,"attention_prefill_scores4")) return 14;
  if(!strcmp(name,"kv_copy_pair")) return 10;
  return 0;
}
static int fault(const char *key,const char *name) {
  const char *v=getenv(key);
  return v && !strcmp(v,name);
}
H clCreateKernel(H p,const char *name,I *err) {
  unsigned n=arity(name);
  if(n && fault("NIMML_KCACHE_CREATE_FAIL",name)) {
    *err=-48; return NULL;
  }
  Object *o=base_create(p,name,err);
  if(o && n) {
    KernelState *s=calloc(1,sizeof(*s));
    if(!s) { base_release(o); *err=-6; return NULL; }
    memcpy(s->name,name,strlen(name)+1);
    s->args=n; o->data=s; ++creates;
    if(fault("NIMML_KCACHE_ERROR_HANDLE",name)) *err=-48;
  }
  return o;
}
I clReleaseKernel(H h) {
  Object *o=h;
  int fail=0;
  if(o && o->data) {
    KernelState *s=o->data;
    fail=fault("NIMML_KCACHE_RELEASE_FAIL",s->name);
    ++releases;
  }
  I rc=base_release(h);
  /* Test double frees even if it reports an error. Real drivers need
   * not, and the library must not retry the released handle. */
  return fail?-48:rc;
}
I clSetKernelArg(H k,U index,size_t bytes,const void *value) {
  Object *o=k;
  KernelState *s=o->data;
  if(s && index==s->args-1 && fault("NIMML_KCACHE_ARG_FAIL",s->name)) return -51;
  I rc=base_arg(k,index,bytes,value);
  if(!rc && s) {
    if(index>=s->args) return -49;
    s->mask|=1u<<index;
  }
  return rc;
}
I clEnqueueNDRangeKernel(H q,H k,U dims,const size_t *off,const size_t *global,
                         const size_t *local,U count,const H *wait,H *event) {
  Object *o=k; KernelState *s=o->data;
  if(s) {
    if(s->mask!=((1u<<s->args)-1)) return -52;
    s->mask=0; ++runs;
    if(fault("NIMML_KCACHE_RUN_FAIL",s->name)) return -54;
  }
  return base_run(q,k,dims,off,global,local,count,wait,event);
}
I clFinish(H q) {
  if(getenv("NIMML_KCACHE_FINISH_FAIL")) return -5;
  return base_finish(q);
}
