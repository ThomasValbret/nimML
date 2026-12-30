/* Included through training_impl.h. Caller-visible inputs are never changed. */
#include "adam.h"
int nml_cl_adam(nml_cl_buffer *p,nml_cl_buffer *g,
                nml_cl_buffer *m,nml_cl_buffer *v,
                float rate,float beta1,float beta2,float epsilon,float decay,
                float correction1,float correction2,int decoupled,
                nml_cl_buffer **out_p,nml_cl_buffer **out_m,nml_cl_buffer **out_v,
                char *err,size_t cap) {
  if (!out_p || !out_m || !out_v || out_p==out_m || out_p==out_v || out_m==out_v)
    return fail(err,cap,NML_CL_INVALID,"Adam requires three distinct output handles");
  *out_p=NULL; *out_m=NULL; *out_v=NULL;
  if (!p || !g || p->owner!=g->owner || p->count!=g->count ||
      (m==NULL)!=(v==NULL) ||
      (m && (m->owner!=p->owner || v->owner!=p->owner ||
             m->count!=p->count || v->count!=p->count)))
    return fail(err,cap,NML_CL_INVALID,"Invalid Adam geometry, moments or context");
  if (!isfinite(rate) || rate<=0 || !isfinite(beta1) || beta1<0 || beta1>=1 ||
      !isfinite(beta2) || beta2<0 || beta2>=1 || !isfinite(epsilon) || epsilon<=0 ||
      !isfinite(decay) || decay<0 || !isfinite(correction1) || correction1<=0 ||
      correction1>1 || !isfinite(correction2) || correction2<=0 || correction2>1 ||
      (decoupled!=0 && decoupled!=1))
    return fail(err,cap,NML_CL_INVALID,"Invalid Adam hyperparameters or corrections");
  nml_cl_context *c=p->owner;
  pthread_mutex_lock(&c->lock);
  int status=live(c,err,cap); nml_cl_buffer *np=NULL,*nm=NULL,*nv=NULL;
  H kernel=NULL;
  if (!status) status=allocate(c,p->count,&np,err,cap);
  if (!status) status=allocate(c,p->count,&nm,err,cap);
  if (!status) status=allocate(c,p->count,&nv,err,cap);
  if (!status && p->count) {
    /* Program is already built. A short-lived kernel object avoids adding
     * mutable optimizer handles to the context or a process-global cache. */
    I rc=0; kernel=c->api.kernel(c->program,"adam_candidate",&rc);
    if (rc || !kernel) status=native(rc?rc:-48,"clCreateKernel(adam)",err,cap);
    if (!status) {
      H old_m=m?m->memory:p->memory, old_v=v?v->memory:p->memory;
      UL count=p->count; I initialized=(m!=NULL), mode=decoupled;
      ARG(kernel,0,p->memory); ARG(kernel,1,g->memory);
      ARG(kernel,2,old_m); ARG(kernel,3,old_v);
      ARG(kernel,4,np->memory); ARG(kernel,5,nm->memory); ARG(kernel,6,nv->memory);
      ARG(kernel,7,count); ARG(kernel,8,initialized); ARG(kernel,9,mode);
      ARG(kernel,10,rate); ARG(kernel,11,beta1); ARG(kernel,12,beta2);
      ARG(kernel,13,epsilon); ARG(kernel,14,decay);
      ARG(kernel,15,correction1); ARG(kernel,16,correction2);
      status=native(rc,"clSetKernelArg(adam)",err,cap);
      if (!status) status=execute(c,kernel,1,&p->count,NULL,err,cap);
    }
  }
  if (kernel) c->api.release_kernel(kernel);
  if (status) {
    if (np) free_locked(np);
    if (nm) free_locked(nm);
    if (nv) free_locked(nv);
  } else { *out_p=np; *out_m=nm; *out_v=nv; }
  pthread_mutex_unlock(&c->lock); return status;
}
