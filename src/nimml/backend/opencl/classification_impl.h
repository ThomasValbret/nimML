/* Included in bridge.c through training_impl.h. Reuse allocator and lock. */
#include "classification.h"
int nml_cl_classify(nml_cl_buffer *x,nml_cl_buffer *labels,
                    int rows,int cols,int op,nml_cl_buffer **out,
                    char *err,size_t cap) {
  if(!out) return fail(err,cap,NML_CL_INVALID,"Nil classification output");
  *out=NULL;
  size_t count=0;
  if(!x || op<0 || op>3 || cols<1 || cols>16777216 ||
      !product(rows,cols,&count) || count!=x->count ||
      (op!=0 && (rows<1 || cols<2 || !labels || labels->owner!=x->owner ||
                  labels->count!=(size_t)rows)))
    return fail(err,cap,NML_CL_INVALID,"Invalid classification geometry/context");
  if(op==0) labels=x;
  nml_cl_context *c=x->owner;
  pthread_mutex_lock(&c->lock);
  int status=live(c,err,cap); nml_cl_buffer *result=NULL; H kernel=NULL;
  const size_t output_count=(op==1 || op==3)?(size_t)rows:count;
  if(!status) status=allocate(c,output_count,&result,err,cap);
  if(!status && rows) {
    I rc=0; kernel=c->api.kernel(c->program,"classify_rows",&rc);
    if(rc || !kernel) status=native(rc?rc:-48,"clCreateKernel(classification)",err,cap);
    if(!status) {
      I nr=rows,nc=cols,operation=op; size_t work=(size_t)rows;
      ARG(kernel,0,x->memory); ARG(kernel,1,labels->memory); ARG(kernel,2,result->memory);
      ARG(kernel,3,nr); ARG(kernel,4,nc); ARG(kernel,5,operation);
      status=native(rc,"clSetKernelArg(classification)",err,cap);
      if(!status) status=execute(c,kernel,1,&work,NULL,err,cap);
    }
  }
  if(kernel) c->api.release_kernel(kernel);
  if(status && result) free_locked(result); else *out=result;
  pthread_mutex_unlock(&c->lock); return status;
}
