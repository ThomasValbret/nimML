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
