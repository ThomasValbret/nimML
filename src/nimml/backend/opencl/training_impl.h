/* Included in bridge.c, sharing its checked allocator, queue lock and ABI. */
int nml_cl_train(nml_cl_buffer *a,nml_cl_buffer *b,int op,int rows,int cols,
                 float rate,nml_cl_buffer **out,char *err,size_t cap) {
  if (!out) return fail(err,cap,NML_CL_INVALID,"Nil training output handle");
  *out=NULL;
  if (!a || op<0 || op>7)
    return fail(err,cap,NML_CL_INVALID,"Invalid OpenCL training operation");
  const int binary=(op>=2 && op<=5);
  if (binary && (!b || b->owner!=a->owner || b->count!=a->count))
    return fail(err,cap,NML_CL_INVALID,"Incompatible OpenCL training operands");
  if (!binary) b=a;
  if (op==4 && (!isfinite(rate) || rate<=0.0f))
    return fail(err,cap,NML_CL_INVALID,"SGD rate must be finite and positive");
  if ((op==3 || op==5) && !a->count)
    return fail(err,cap,NML_CL_INVALID,"Mean MSE requires nonempty tensors");
  size_t output_count=a->count, geometry=0;
  if (op<=1) {
    if (!product(rows,cols,&geometry) || geometry!=a->count)
      return fail(err,cap,NML_CL_INVALID,"Invalid training matrix geometry");
    if (op==1) output_count=(size_t)cols;
  }
  if (op==5 || op==6) output_count=a->count/256+(a->count%256!=0);
  nml_cl_context *c=a->owner; pthread_mutex_lock(&c->lock);
  int status=live(c,err,cap); nml_cl_buffer *result=NULL;
  if (!status) status=allocate(c,output_count,&result,err,cap);
  if (!status && output_count) {
    I rc=0;
    if (!a->count) {
      H kernel=c->kernels[2]; UL count=output_count;
      ARG(kernel,0,result->memory); ARG(kernel,1,count);
      status=native(rc,"clSetKernelArg(empty sum)",err,cap);
      if (!status) status=execute(c,kernel,1,&output_count,NULL,err,cap);
    } else {
      H kernel=c->kernels[5]; UL count=a->count, count_out=output_count;
      I operation=op, nr=rows, nc=cols;
      ARG(kernel,0,a->memory); ARG(kernel,1,b->memory); ARG(kernel,2,result->memory);
      ARG(kernel,3,count); ARG(kernel,4,count_out); ARG(kernel,5,operation);
      ARG(kernel,6,nr); ARG(kernel,7,nc); ARG(kernel,8,rate);
      status=native(rc,"clSetKernelArg(training)",err,cap);
      if (!status) status=execute(c,kernel,1,&output_count,NULL,err,cap);
    }
  }
  if (status && result) free_locked(result); else *out=result;
  pthread_mutex_unlock(&c->lock); return status;
}
#include "adam_impl.h"
#include "classification_impl.h"
#include "convolution_impl.h"
#include "pooling_impl.h"
#include "finite_group_impl.h"
#include "normalization_impl.h"
#include "attention_impl.h"
#include "decode_impl.h"
#include "decoder_impl.h"
