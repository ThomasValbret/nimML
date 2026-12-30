/* Included in bridge.c. Reuse its ownership, queue mutex and checked allocator. */
#include "convolution.h"
static int conv_count(int a,int b,int c,int d,size_t *out) {
  const int dims[4]={a,b,c,d}; size_t value=1;
  for(int i=0;i<4;++i) {
    if(dims[i]<0 || (dims[i] && value>(SIZE_MAX/sizeof(float))/(size_t)dims[i])) return 0;
    value*=(size_t)dims[i];
  }
  *out=value; return 1;
}
static int conv_geometry(const nml_cl_conv2d_spec *s,int *oh,int *ow,
                         size_t *xc,size_t *wc,size_t *yc) {
  if(!s || s->n<0 || s->ci<1 || s->h<1 || s->w<1 || s->co<1 ||
      s->kh<1 || s->kw<1 || s->sh<1 || s->sw<1 || s->ph<0 || s->pw<0 ||
      s->dh<1 || s->dw<1 || s->groups<1 || s->ci%s->groups || s->co%s->groups) return 0;
  const int64_t eh=(int64_t)(s->kh-1)*s->dh+1, ew=(int64_t)(s->kw-1)*s->dw+1;
  const int64_t ah=(int64_t)s->h+2*(int64_t)s->ph, aw=(int64_t)s->w+2*(int64_t)s->pw;
  if(eh>ah || ew>aw) return 0;
  const int64_t height=(ah-eh)/s->sh+1, width=(aw-ew)/s->sw+1;
  if(height>INT_MAX || width>INT_MAX) return 0;
  *oh=(int)height; *ow=(int)width;
  return conv_count(s->n,s->ci,s->h,s->w,xc) &&
         conv_count(s->co,s->ci/s->groups,s->kh,s->kw,wc) &&
         conv_count(s->n,s->co,*oh,*ow,yc);
}
static int conv_launch(nml_cl_context *c,nml_cl_buffer *x,nml_cl_buffer *w,
                        nml_cl_buffer *bias,nml_cl_buffer *grad,nml_cl_buffer *out,
                        const nml_cl_conv2d_spec *s,int oh,int ow,int op,
                        char *err,size_t cap) {
  if(!out->count) return 0;
  I rc=0; H kernel=c->api.kernel(c->program,"conv2d_direct",&rc);
  if(rc || !kernel) {
    if(kernel) c->api.release_kernel(kernel);
    return native(rc?rc:-48,"clCreateKernel(conv2d)",err,cap);
  }
  /* Empty N: x/grad have no cl_mem; use a valid unused weight handle.
   * The weight and bias gradients are still initialized to zero by the kernel. */
  H hx=x->memory?x->memory:w->memory, hw=w->memory;
  H hb=bias?bias->memory:hw, hg=grad && grad->memory?grad->memory:hw;
  I geometry[]={s->n,s->ci,s->h,s->w,s->co,s->kh,s->kw,
                s->sh,s->sw,s->ph,s->pw,s->dh,s->dw,s->groups,oh,ow,op,bias!=NULL};
  UL count=out->count;
  ARG(kernel,0,hx); ARG(kernel,1,hw); ARG(kernel,2,hb);
  ARG(kernel,3,hg); ARG(kernel,4,out->memory);
  for(U i=0;i<18;++i) ARG(kernel,5+i,geometry[i]);
  ARG(kernel,23,count);
  int status=native(rc,"clSetKernelArg(conv2d)",err,cap);
  if(!status) status=execute(c,kernel,1,&out->count,NULL,err,cap);
  c->api.release_kernel(kernel); return status;
}
int nml_cl_conv2d(nml_cl_buffer *x,nml_cl_buffer *w,nml_cl_buffer *bias,
                  const nml_cl_conv2d_spec *s,nml_cl_buffer **out,char *err,size_t cap) {
  if(!out) return fail(err,cap,NML_CL_INVALID,"Nil convolution output handle");
  *out=NULL; int oh,ow; size_t xc,wc,yc;
  if(!conv_geometry(s,&oh,&ow,&xc,&wc,&yc) || !x || !w || x->owner!=w->owner ||
      x->count!=xc || w->count!=wc || (bias &&
      (bias->owner!=x->owner || bias->count!=(size_t)s->co)))
    return fail(err,cap,NML_CL_INVALID,"Invalid convolution geometry or context");
  nml_cl_context *c=x->owner; pthread_mutex_lock(&c->lock);
  int status=live(c,err,cap); nml_cl_buffer *result=NULL;
  if(!status) status=allocate(c,yc,&result,err,cap);
  if(!status) status=conv_launch(c,x,w,bias,NULL,result,s,oh,ow,0,err,cap);
  if(status && result) free_locked(result); else *out=result;
  pthread_mutex_unlock(&c->lock); return status;
}
int nml_cl_conv2d_backward(nml_cl_buffer *x,nml_cl_buffer *w,nml_cl_buffer *grad,
                           const nml_cl_conv2d_spec *s,nml_cl_buffer **dx,
                           nml_cl_buffer **dw,nml_cl_buffer **db,char *err,size_t cap) {
  if(!dx || !dw || !db || dx==dw || dx==db || dw==db)
    return fail(err,cap,NML_CL_INVALID,"Convolution backward requires distinct outputs");
  *dx=NULL; *dw=NULL; *db=NULL; int oh,ow; size_t xc,wc,yc;
  if(!conv_geometry(s,&oh,&ow,&xc,&wc,&yc) || !x || !w || !grad ||
      x->owner!=w->owner || x->owner!=grad->owner ||
      x->count!=xc || w->count!=wc || grad->count!=yc)
    return fail(err,cap,NML_CL_INVALID,"Invalid convolution backward geometry or context");
  nml_cl_context *c=x->owner; pthread_mutex_lock(&c->lock);
  int status=live(c,err,cap); nml_cl_buffer *results[3]={NULL,NULL,NULL};
  const size_t counts[3]={xc,wc,(size_t)s->co};
  for(int i=0;i<3 && !status;++i) status=allocate(c,counts[i],&results[i],err,cap);
  for(int i=0;i<3 && !status;++i)
    status=conv_launch(c,x,w,NULL,grad,results[i],s,oh,ow,i+1,err,cap);
  if(status) { for(int i=0;i<3;++i) if(results[i]) free_locked(results[i]); }
  else { *dx=results[0]; *dw=results[1]; *db=results[2]; }
  pthread_mutex_unlock(&c->lock); return status;
}
