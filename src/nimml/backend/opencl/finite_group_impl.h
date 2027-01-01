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

/* Called with the queue mutex held. No other queue user can intervene.
 * A blocking read explicitly waits for the producer event, so an errored
 * kernel cannot be mistaken for a successful scan of reused storage.
 * Only release_event is required on ordinary (unprofiled) contexts. */
static int finite_event_ready(nml_cl_context *c) {
  if (c->api.release_event) return 1;
  if (!c->finite_event_lookup) {
    c->finite_event_lookup=1;
    void *symbol=dlsym(c->api.lib,"clReleaseEvent");
    _Static_assert(sizeof(c->api.release_event)==sizeof(symbol),"event release pointer ABI");
    if (symbol) memcpy(&c->api.release_event,&symbol,sizeof(symbol));
  }
  return c->api.release_event!=NULL;
}
static int finite_read_locked(nml_cl_context *c,H kernel,nml_cl_buffer *flag,
                              float *value,char *err,size_t cap) {
  size_t global=1;
  float candidate=-1.0f;
  if (!finite_event_ready(c)) {
    /* Optional symbol absent: preserve the old, fully synchronous path. */
    int status=execute(c,kernel,1,&global,NULL,err,cap);
    if (status) return status;
    I rc=c->api.read(c->queue,flag->memory,1,0,sizeof(candidate),&candidate,0,NULL,NULL);
    if (rc) cache_block(c);
    status=native(rc,"clEnqueueReadBuffer(direct finite fallback)",err,cap);
    if (!status) *value=candidate;
    return status;
  }

  H producer=NULL,reader=NULL;
  I run_rc=c->api.run(c->queue,kernel,1,NULL,&global,NULL,0,NULL,&producer);
  I read_rc=0;
  int read_attempted=0;
  /* A successful enqueue with no event violates the dependency contract.
   * Do not read a possibly stale flag; fail closed and drain. */
  if (!run_rc && !producer) run_rc=-58;
  if (!run_rc) {
    read_attempted=1;
    read_rc=c->api.read(c->queue,flag->memory,1,0,sizeof(candidate),&candidate,
                       1,&producer,c->profiling?&reader:NULL);
  }
  I rc=run_rc?run_rc:read_rc;
  if (rc) {
    /* The blocking read did not establish successful completion. Preserve
     * the original error, attempt to drain, and prohibit buffer recycling.
     * OpenCL retains objects referenced by accepted commands. No recovery
     * from a broken driver or claim of physical reclamation is made. */
    (void)c->api.finish(c->queue);
    cache_block(c);
  }

  if (c->profiling) {
    /* Success of the dependent blocking read proves producer completion.
     * On failure conservatively mark the producer unsuccessful, rather
     * than claim successful execution from enqueue status alone. */
    profile_command(c,&c->profile.kernels,rc,producer,0);
    if (read_attempted)
      profile_command(c,&c->profile.downloads,read_rc,reader,sizeof(candidate));
  } else if (producer) {
    I dropped=c->api.release_event(producer);
    if (dropped && !rc) {
      cache_block(c);
      return native(dropped,"clReleaseEvent(direct finite)",err,cap);
    }
  }
  int status=native(rc,run_rc?"clEnqueueNDRangeKernel(direct finite)":
                         "clEnqueueReadBuffer(dependent finite)",err,cap);
  if (!status) *value=candidate;
  return status;
}

static int finite_direct_impl(nml_cl_buffer *a,nml_cl_buffer *b,nml_cl_buffer *d,
                         nml_cl_buffer **out,float *value,char *err,size_t cap) {
  if (out) *out=NULL;
  if (value) *value=-1.0f;
  if ((!out && !value) || (out && value))
    return fail(err,cap,NML_CL_INVALID,"Invalid direct finite output");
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
      if (!status) {
        if (value) status=finite_read_locked(c,kernel,flag,value,err,cap);
        else status=execute(c,kernel,1,&global,NULL,err,cap);
      }
    }
  }
  if (flag && (status || value)) free_locked(flag);
  else if (out) *out=flag;
  pthread_mutex_unlock(&c->lock);
  return status;
}

int nml_cl_finite_direct(nml_cl_buffer *a,nml_cl_buffer *b,nml_cl_buffer *d,
                         nml_cl_buffer **out,char *err,size_t cap) {
  return finite_direct_impl(a,b,d,out,NULL,err,cap);
}
int nml_cl_finite_direct_read(nml_cl_buffer *a,nml_cl_buffer *b,nml_cl_buffer *d,
                              float *value,char *err,size_t cap) {
  return finite_direct_impl(a,b,d,NULL,value,err,cap);
}
