/* Included in bridge.c, sharing its checked allocator and queue lock. */
#include "finite_group.h"
int nml_cl_finite_group(nml_cl_buffer *a,nml_cl_buffer *b,nml_cl_buffer *d,
                        nml_cl_buffer **out,char *err,size_t cap) {
  if (!out) return fail(err,cap,NML_CL_INVALID,"Nil finite-group output");
  *out=NULL;
  if (!a || !b || a->owner!=b->owner || (d && d->owner!=a->owner))
    return fail(err,cap,NML_CL_INVALID,"Incompatible finite-group operands");
  size_t maximum=a->count>b->count?a->count:b->count;
  if (d && d->count>maximum) maximum=d->count;
  size_t blocks=maximum/256+(maximum%256!=0);
  if (blocks>INT_MAX)
    return fail(err,cap,NML_CL_INVALID,"Finite-group reduction geometry exceeds int32");
  nml_cl_context *c=a->owner;
  pthread_mutex_lock(&c->lock);
  int status=live(c,err,cap);
  nml_cl_buffer *result=NULL;
  if (!status) status=allocate(c,blocks,&result,err,cap);
  if (!status && blocks) {
    I rc=0;
    if (!c->finite_group) {
      H kernel=c->api.kernel(c->program,"finite_group_partials",&rc);
      if (rc || !kernel) {
        if (kernel) c->api.release_kernel(kernel);
        status=native(rc?rc:-48,"clCreateKernel(finite group)",err,cap);
      } else c->finite_group=kernel;
    }
    if (!status) {
      H kernel=c->finite_group;
      /* The ICD may reject a NULL cl_mem even when its count is zero.
       * Bind an actual nonempty buffer for unused slots; never read it. */
      H dummy=a->count?a->memory:(b->count?b->memory:d->memory);
      H pa=a->count?a->memory:dummy;
      H pb=b->count?b->memory:dummy;
      H pd=d && d->count?d->memory:dummy;
      UL na=a->count,nb=b->count,nd=d?d->count:0;
      ARG(kernel,0,pa); ARG(kernel,1,pb); ARG(kernel,2,pd);
      ARG(kernel,3,na); ARG(kernel,4,nb); ARG(kernel,5,nd);
      ARG(kernel,6,result->memory);
      status=native(rc,"clSetKernelArg(finite group)",err,cap);
      if (!status) status=execute(c,kernel,1,&blocks,NULL,err,cap);
    }
  }
  if (status && result) free_locked(result); else *out=result;
  pthread_mutex_unlock(&c->lock);
  return status;
}

int nml_cl_finite_direct(nml_cl_buffer *a,nml_cl_buffer *b,nml_cl_buffer *d,
                         nml_cl_buffer **out,char *err,size_t cap) {
  if (!out) return fail(err,cap,NML_CL_INVALID,"Nil direct finite output");
  *out=NULL;
  if (!a || (d && !b) || (b && b->owner!=a->owner) || (d && d->owner!=a->owner))
    return fail(err,cap,NML_CL_INVALID,"Incompatible direct finite operands");
  size_t remaining=NML_CL_DIRECT_FINITE_LIMIT;
  nml_cl_buffer *values[]={a,b,d};
  for (int i=0;i<3;++i) {
    size_t count=values[i]?values[i]->count:0;
    if (count>remaining) return fail(err,cap,NML_CL_INVALID,"Direct finite group exceeds bound");
    remaining-=count;
  }
  nml_cl_context *ctx=a->owner;
  pthread_mutex_lock(&ctx->lock);
  /* ARG uses the conventional context variable c. */
  nml_cl_context *c=ctx;
  int status=live(c,err,cap);
  nml_cl_buffer *flag=NULL;
  if (!status) status=allocate(c,1,&flag,err,cap);
  if (!status) {
    I rc=0;
    if (!c->finite_direct) {
      H kernel=c->api.kernel(c->program,"finite_direct",&rc);
      if (rc || !kernel) {
        if (kernel) c->api.release_kernel(kernel);
        status=native(rc?rc:-48,"clCreateKernel(direct finite)",err,cap);
      } else c->finite_direct=kernel;
    }
    if (!status) {
      H kernel=c->finite_direct;
      /* Empty or missing arguments never read. Bind a valid memory object
       * even for an all-empty group, to support strict ICDs. */
      UL na=a->count,nb=b?b->count:0,nd=d?d->count:0;
      H pa=na?a->memory:flag->memory;
      H pb=nb?b->memory:flag->memory;
      H pd=nd?d->memory:flag->memory;
      ARG(kernel,0,pa); ARG(kernel,1,pb); ARG(kernel,2,pd);
      ARG(kernel,3,na); ARG(kernel,4,nb); ARG(kernel,5,nd);
      ARG(kernel,6,flag->memory);
      status=native(rc,"clSetKernelArg(direct finite)",err,cap);
      size_t global=1;
      if (!status) status=execute(c,kernel,1,&global,NULL,err,cap);
    }
  }
  if (status && flag) free_locked(flag); else *out=flag;
  pthread_mutex_unlock(&c->lock);
  return status;
}
