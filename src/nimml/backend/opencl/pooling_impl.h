/* Included in bridge.c. Reuse its ownership, checked allocator and queue. */
#include "pooling.h"
static int pool_count(int n,int c,int h,int w,size_t *out) {
  size_t v=(size_t)n;
  const int dims[]={c,h,w};
  for(int i=0;i<3;++i) {
    if(v>SIZE_MAX/(size_t)dims[i]) return 0;
    v*=(size_t)dims[i];
  }
  if(v>SIZE_MAX/sizeof(float)) return 0;
  *out=v; return 1;
}
int nml_cl_pool2d(nml_cl_buffer *x,nml_cl_buffer *g,
                  const nml_cl_pool2d_spec *s,int backward,
                  nml_cl_buffer **out,char *err,size_t cap) {
  if(!out) return fail(err,cap,NML_CL_INVALID,"Nil pooling output");
  *out=NULL;
  if(!x || !s || s->n<0 || s->c<1 || s->h<1 || s->w<1 ||
      s->kh<1 || s->kw<1 || s->sh<1 || s->sw<1 ||
      s->kh>s->h || s->kw>s->w || (s->mode!=0 && s->mode!=1) ||
      (backward!=0 && backward!=1))
    return fail(err,cap,NML_CL_INVALID,"Invalid pooling geometry/mode");
  int oh=(s->h-s->kh)/s->sh+1, ow=(s->w-s->kw)/s->sw+1;
  size_t input_count,output_count;
  if(!pool_count(s->n,s->c,s->h,s->w,&input_count) ||
      !pool_count(s->n,s->c,oh,ow,&output_count) || x->count!=input_count ||
      (backward && (!g || g->owner!=x->owner || g->count!=output_count)))
    return fail(err,cap,NML_CL_INVALID,"Invalid pooling counts/context");
  if(!backward) g=x;
  nml_cl_context *c=x->owner;
  pthread_mutex_lock(&c->lock);
  int status=live(c,err,cap); nml_cl_buffer *result=NULL; H kernel=NULL;
  size_t count=backward?input_count:output_count;
  if(!status) status=allocate(c,count,&result,err,cap);
  if(!status && count) {
    I rc=0;
    kernel=c->api.kernel(c->program,"pool2d_values",&rc);
    if(rc || !kernel) status=native(rc?rc:-48,"clCreateKernel(pooling)",err,cap);
    if(!status) {
      UL total=count;
      I h=s->h,w=s->w,kh=s->kh,kw=s->kw,sh=s->sh,sw=s->sw;
      I ho=oh,wo=ow,mode=s->mode,bwd=backward;
      ARG(kernel,0,x->memory); ARG(kernel,1,g->memory); ARG(kernel,2,result->memory);
      ARG(kernel,3,total); ARG(kernel,4,h); ARG(kernel,5,w);
      ARG(kernel,6,kh); ARG(kernel,7,kw); ARG(kernel,8,sh); ARG(kernel,9,sw);
      ARG(kernel,10,ho); ARG(kernel,11,wo); ARG(kernel,12,mode); ARG(kernel,13,bwd);
      status=native(rc,"clSetKernelArg(pooling)",err,cap);
      if(!status) status=execute(c,kernel,1,&count,NULL,err,cap);
    }
  }
  if(kernel) c->api.release_kernel(kernel);
  if(status && result) free_locked(result); else *out=result;
  pthread_mutex_unlock(&c->lock); return status;
}
