/* Included after decode_impl.h; synchronous outputs, no operand writes. */
#include "decoder.h"
int nml_cl_head_layout(nml_cl_buffer *x,int batch,int tokens,int heads,int width,
    int unpack,nml_cl_buffer **out,char *err,size_t cap) {
  if(!out) return fail(err,cap,NML_CL_INVALID,"Nil head layout output");
  *out=NULL; size_t rows=0,count=0;
  if(!x || batch<0 || tokens<0 || heads<=0 || width<=0 ||
     (unpack!=0 && unpack!=1) ||
     !attn_count(batch,heads,tokens,width,&rows,&count) || x->count!=count)
    return fail(err,cap,NML_CL_INVALID,"Invalid head layout geometry");
  nml_cl_context *c=x->owner;
  pthread_mutex_lock(&c->lock);
  int status=live(c,err,cap); nml_cl_buffer *y=NULL; H kernel=NULL;
  if(!status) status=allocate(c,count,&y,err,cap);
  if(!status && count) {
    kernel=decode_kernel(c,"decoder_head_layout",&status,err,cap);
    if(!status) {
      I rc=0,t=tokens,h=heads,d=width,u=unpack; UL total=count;
      ARG(kernel,0,x->memory); ARG(kernel,1,y->memory); ARG(kernel,2,total);
      ARG(kernel,3,t); ARG(kernel,4,h); ARG(kernel,5,d); ARG(kernel,6,u);
      status=native(rc,"clSetKernelArg(head layout)",err,cap);
      if(!status) status=execute(c,kernel,1,&count,NULL,err,cap);
    }
  }
  if(kernel) c->api.release_kernel(kernel);
  if(status && y) free_locked(y); else *out=y;
  pthread_mutex_unlock(&c->lock); return status;
}
int nml_cl_swiglu(nml_cl_buffer *gate,nml_cl_buffer *up,
    nml_cl_buffer **out,char *err,size_t cap) {
  if(!out) return fail(err,cap,NML_CL_INVALID,"Nil SwiGLU output");
  *out=NULL;
  if(!gate || !up || gate->owner!=up->owner || gate->count!=up->count)
    return fail(err,cap,NML_CL_INVALID,"Invalid SwiGLU operands");
  nml_cl_context *c=gate->owner;
  pthread_mutex_lock(&c->lock);
  int status=live(c,err,cap); nml_cl_buffer *y=NULL; H kernel=NULL;
  if(!status) status=allocate(c,gate->count,&y,err,cap);
  if(!status && gate->count) {
    kernel=decode_kernel(c,"decoder_swiglu",&status,err,cap);
    if(!status) {
      I rc=0; UL total=gate->count;
      ARG(kernel,0,gate->memory); ARG(kernel,1,up->memory);
      ARG(kernel,2,y->memory); ARG(kernel,3,total);
      status=native(rc,"clSetKernelArg(SwiGLU)",err,cap);
      if(!status) status=execute(c,kernel,1,&gate->count,NULL,err,cap);
    }
  }
  if(kernel) c->api.release_kernel(kernel);
  if(status && y) free_locked(y); else *out=y;
  pthread_mutex_unlock(&c->lock); return status;
}
int nml_cl_embedding(nml_cl_buffer *ids,nml_cl_buffer *weight,int vocab,int width,
    nml_cl_buffer **out,char *err,size_t cap) {
  if(!out) return fail(err,cap,NML_CL_INVALID,"Nil embedding output");
  *out=NULL; size_t wc=0;
  if(!ids || !weight || ids->owner!=weight->owner || vocab<=0 || vocab>16777216 ||
      width<=0 || !product(vocab,width,&wc) || wc!=weight->count ||
      ids->count>SIZE_MAX/sizeof(float)/(size_t)width)
    return fail(err,cap,NML_CL_INVALID,"Invalid embedding geometry");
  size_t count=ids->count*(size_t)width;
  nml_cl_context *c=ids->owner;
  pthread_mutex_lock(&c->lock);
  int status=live(c,err,cap); nml_cl_buffer *y=NULL; H kernel=NULL;
  if(!status) status=allocate(c,count,&y,err,cap);
  if(!status && count) {
    kernel=decode_kernel(c,"decoder_embedding",&status,err,cap);
    if(!status) {
      I rc=0,n=vocab,d=width; UL total=count;
      ARG(kernel,0,ids->memory); ARG(kernel,1,weight->memory);
      ARG(kernel,2,y->memory); ARG(kernel,3,total); ARG(kernel,4,n); ARG(kernel,5,d);
      status=native(rc,"clSetKernelArg(embedding)",err,cap);
      if(!status) status=execute(c,kernel,1,&count,NULL,err,cap);
    }
  }
  if(kernel) c->api.release_kernel(kernel);
  if(status && y) free_locked(y); else *out=y;
  pthread_mutex_unlock(&c->lock); return status;
}

int nml_cl_greedy_last(nml_cl_buffer *x,int batch,int tokens,int vocab,
    nml_cl_buffer **out,char *err,size_t cap) {
  if(!out) return fail(err,cap,NML_CL_INVALID,"Nil greedy output");
  *out=NULL; size_t rows=0,count=0;
  if(!x || batch<=0 || tokens<=0 || vocab<=0 || vocab>16777216 ||
     !attn_count(batch,1,tokens,vocab,&rows,&count) || x->count!=count)
    return fail(err,cap,NML_CL_INVALID,"Invalid greedy logits geometry");
  nml_cl_context *c=x->owner;
  pthread_mutex_lock(&c->lock);
  int status=live(c,err,cap); nml_cl_buffer *y=NULL; H kernel=NULL;
  if(!status) status=allocate(c,(size_t)batch,&y,err,cap);
  if(!status) {
    kernel=decode_kernel(c,"decoder_greedy_last",&status,err,cap);
    if(!status) {
      I rc=0,b=batch,t=tokens,v=vocab; size_t global=(size_t)batch;
      ARG(kernel,0,x->memory); ARG(kernel,1,y->memory); ARG(kernel,2,b);
      ARG(kernel,3,t); ARG(kernel,4,v);
      status=native(rc,"clSetKernelArg(greedy)",err,cap);
      if(!status) status=execute(c,kernel,1,&global,NULL,err,cap);
    }
  }
  if(kernel) c->api.release_kernel(kernel);
  if(status && y) free_locked(y); else *out=y;
  pthread_mutex_unlock(&c->lock); return status;
}
