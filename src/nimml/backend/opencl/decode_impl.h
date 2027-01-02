/* Included after attention_impl.h. Reuse its stable ordered softmax. */
#include "decode.h"
static int kv_count(int batch,int heads,int cap,int width,size_t *count) {
  size_t rows=0;
  return batch>0 && heads>0 && cap>0 && width>0 &&
    attn_count(batch,heads,cap,width,&rows,count);
}
static int kv_buffers(nml_cl_buffer *k,nml_cl_buffer *v,int batch,int heads,
    int cap,int width) {
  size_t count=0;
  return k && v && k!=v && k->owner==v->owner &&
    kv_count(batch,heads,cap,width,&count) && k->count==count && v->count==count;
}
static H decode_kernel(nml_cl_context *c,const char *name,int *status,char *err,size_t cap) {
  I rc=0; H kernel=c->api.kernel(c->program,name,&rc);
  if(rc || !kernel) {
    if(kernel) c->api.release_kernel(kernel);
    *status=native(rc?rc:-48,"clCreateKernel(decode)",err,cap);
    return NULL;
  }
  return kernel;
}
static int kv_copy(nml_cl_context *c,nml_cl_buffer *sk,nml_cl_buffer *sv,
    nml_cl_buffer *dk,nml_cl_buffer *dv,size_t count,int width,int tokens,
    int src_stride,int dst_stride,int offset,int reuse_kernel,char *err,size_t cap) {
  if(!count) return 0;
  int status=0;
  H kernel=reuse_kernel?decoder_kernel_get(c,"kv_copy_pair",&status,err,cap):
                       decode_kernel(c,"kv_copy_pair",&status,err,cap);
  if(!status) {
    I rc=0,d=width,t=tokens,ss=src_stride,ds=dst_stride,o=offset;
    UL total=count;
    ARG(kernel,0,sk->memory); ARG(kernel,1,sv->memory);
    ARG(kernel,2,dk->memory); ARG(kernel,3,dv->memory); ARG(kernel,4,total);
    ARG(kernel,5,d); ARG(kernel,6,t); ARG(kernel,7,ss); ARG(kernel,8,ds); ARG(kernel,9,o);
    status=native(rc,"clSetKernelArg(KV copy)",err,cap);
    if(!status) status=execute(c,kernel,1,&count,NULL,err,cap);
  }
  if(reuse_kernel) decoder_kernel_done(c,kernel,status);
  else if(kernel) c->api.release_kernel(kernel);
  return status;
}
int nml_cl_kv_create(nml_cl_context *c,int batch,int heads,int capacity,int width,
    nml_cl_buffer **out_k,nml_cl_buffer **out_v,char *err,size_t cap) {
  if(!out_k || !out_v || out_k==out_v)
    return fail(err,cap,NML_CL_INVALID,"Distinct KV outputs required");
  *out_k=NULL; *out_v=NULL;
  size_t count=0;
  if(!c || !kv_count(batch,heads,capacity,width,&count))
    return fail(err,cap,NML_CL_INVALID,"Invalid KV capacity geometry");
  pthread_mutex_lock(&c->lock);
  int status=live(c,err,cap); nml_cl_buffer *k=NULL,*v=NULL;
  if(!status) status=allocate(c,count,&k,err,cap);
  if(!status) status=allocate(c,count,&v,err,cap);
  /* Private uninitialized tail is never read or exposed. */
  if(status) { if(k) free_locked(k); if(v) free_locked(v); }
  else { *out_k=k; *out_v=v; }
  pthread_mutex_unlock(&c->lock); return status;
}
static int kv_step_impl(nml_cl_buffer *q,nml_cl_buffer *nk,nml_cl_buffer *nv,
    nml_cl_buffer *keys,nml_cl_buffer *values,const nml_cl_attention_spec *s,
    int capacity,int fuse,nml_cl_buffer **out,char *err,size_t cap) {
  if(!out) return fail(err,cap,NML_CL_INVALID,"Nil KV attention output");
  *out=NULL;
  if(!q || !nk || !nv || !s ||
     !kv_buffers(keys,values,s->batch,s->kv_heads,capacity,s->width) ||
     q->owner!=keys->owner || nk->owner!=keys->owner || nv->owner!=keys->owner ||
     q==keys || q==values || nk==keys || nk==values || nv==keys || nv==values ||
     s->query_heads<=0 || s->query_heads%s->kv_heads ||
     s->queries<=0 || s->causal!=1 || s->query_offset<0 ||
     s->query_offset>capacity || s->queries>capacity-s->query_offset ||
     s->keys!=s->query_offset+s->queries || !isfinite(s->scale) || s->scale<=0)
    return fail(err,cap,NML_CL_INVALID,"Invalid KV step geometry or context");
  size_t qr=0,qc=0,kr=0,kc=0;
  if(!attn_count(s->batch,s->query_heads,s->queries,s->width,&qr,&qc) ||
     !attn_count(s->batch,s->kv_heads,s->queries,s->width,&kr,&kc) ||
     q->count!=qc || nk->count!=kc || nv->count!=kc ||
     qr>SIZE_MAX/(2*sizeof(float)))
    return fail(err,cap,NML_CL_INVALID,"Invalid KV chunk counts");
  nml_cl_context *c=q->owner;
  pthread_mutex_lock(&c->lock);
  int status=live(c,err,cap);
  nml_cl_buffer *y=NULL,*stats=NULL; H kernel=NULL;
  /* Allocate before writing any tail. No committed prefix is modified.
   * Keep the copy as a separate completed command: grouped query heads
   * can consume the same KV, so cross-work-item fusion would race. */
  fuse=attn_forward_mode(c,s,fuse);
  if(!status) status=allocate(c,qc,&y,err,cap);
  if(!status && !fuse) status=allocate(c,2*qr,&stats,err,cap);
  if(!status) kernel=fuse?decoder_kernel_get(c,attn_forward_name(fuse),&status,err,cap):
                          attn_kernel(c,&status,err,cap);
  if(!status) status=kv_copy(c,nk,nv,keys,values,kc,s->width,s->queries,
                            s->queries,capacity,s->query_offset,fuse,err,cap);
  if(!status) {
    if(fuse) status=attn_fused_run(c,kernel,q,keys,values,y,s,qr,capacity,err,cap);
    else {
      status=attn_run(c,kernel,q,keys,values,NULL,stats,NULL,NULL,NULL,
                      s,qr,kr,capacity,0,err,cap);
      if(!status) status=attn_run(c,kernel,q,keys,values,NULL,stats,NULL,y,NULL,
                                  s,qr,kr,capacity,1,err,cap);
    }
  }
  if(fuse) decoder_kernel_done(c,kernel,status);
  else if(kernel) c->api.release_kernel(kernel);
  if(stats) free_locked(stats);
  if(status && y) free_locked(y); else *out=y;
  pthread_mutex_unlock(&c->lock); return status;
}
int nml_cl_kv_step(nml_cl_buffer *q,nml_cl_buffer *nk,nml_cl_buffer *nv,
    nml_cl_buffer *keys,nml_cl_buffer *values,const nml_cl_attention_spec *s,
    int capacity,nml_cl_buffer **out,char *err,size_t cap) {
  return kv_step_impl(q,nk,nv,keys,values,s,capacity,0,out,err,cap);
}
int nml_cl_decoder_kv_step(nml_cl_buffer *q,nml_cl_buffer *nk,nml_cl_buffer *nv,
    nml_cl_buffer *keys,nml_cl_buffer *values,const nml_cl_attention_spec *s,
    int capacity,nml_cl_buffer **out,char *err,size_t cap) {
  return kv_step_impl(q,nk,nv,keys,values,s,capacity,1,out,err,cap);
}
int nml_cl_decoder_prefill_kv_step(nml_cl_buffer *q,nml_cl_buffer *nk,nml_cl_buffer *nv,
    nml_cl_buffer *keys,nml_cl_buffer *values,const nml_cl_attention_spec *s,
    int capacity,nml_cl_buffer **out,char *err,size_t cap) {
  return kv_step_impl(q,nk,nv,keys,values,s,capacity,2,out,err,cap);
}
int nml_cl_decoder_prefill_kv_step4(nml_cl_buffer *q,nml_cl_buffer *nk,nml_cl_buffer *nv,
    nml_cl_buffer *keys,nml_cl_buffer *values,const nml_cl_attention_spec *s,
    int capacity,nml_cl_buffer **out,char *err,size_t cap) {
  return kv_step_impl(q,nk,nv,keys,values,s,capacity,3,out,err,cap);
}
int nml_cl_kv_snapshot(nml_cl_buffer *keys,nml_cl_buffer *values,int batch,int heads,
    int capacity,int width,int length,nml_cl_buffer **out_k,nml_cl_buffer **out_v,
    char *err,size_t cap) {
  if(!out_k || !out_v || out_k==out_v)
    return fail(err,cap,NML_CL_INVALID,"Distinct snapshot outputs required");
  *out_k=NULL; *out_v=NULL;
  size_t rows=0,count=0;
  if(!kv_buffers(keys,values,batch,heads,capacity,width) || length<0 || length>capacity ||
     !attn_count(batch,heads,length,width,&rows,&count))
    return fail(err,cap,NML_CL_INVALID,"Invalid KV prefix geometry");
  nml_cl_context *c=keys->owner;
  pthread_mutex_lock(&c->lock);
  int status=live(c,err,cap); nml_cl_buffer *k=NULL,*v=NULL;
  if(!status) status=allocate(c,count,&k,err,cap);
  if(!status) status=allocate(c,count,&v,err,cap);
  if(!status) status=kv_copy(c,keys,values,k,v,count,width,length,capacity,length,0,0,err,cap);
  if(status) { if(k) free_locked(k); if(v) free_locked(v); }
  else { *out_k=k; *out_v=v; }
  pthread_mutex_unlock(&c->lock); return status;
}
int nml_cl_rope(nml_cl_buffer *x,nml_cl_buffer *table,int batch,int heads,
    int tokens,int width,int rd,int positions,int offset,int layout,
    int inverse,nml_cl_buffer **out,char *err,size_t cap) {
  if(!out) return fail(err,cap,NML_CL_INVALID,"Nil rotary output");
  *out=NULL;
  size_t rows=0,count=0,tc=0;
  if(!x || !table || x->owner!=table->owner || batch<0 || heads<=0 ||
     tokens<0 || width<=0 || rd<=0 || rd>width || rd%2 ||
     positions<=0 || offset<0 || offset>positions || tokens>positions-offset ||
     (layout!=0 && layout!=1) || (inverse!=0 && inverse!=1) ||
     !attn_count(batch,heads,tokens,width,&rows,&count) ||
     !product(positions,rd,&tc) || count!=x->count || tc!=table->count)
    return fail(err,cap,NML_CL_INVALID,"Invalid rotary geometry or context");
  nml_cl_context *c=x->owner;
  pthread_mutex_lock(&c->lock);
  int status=live(c,err,cap); nml_cl_buffer *y=NULL; H kernel=NULL;
  if(!status) status=allocate(c,count,&y,err,cap);
  if(!status && count) {
    kernel=decode_kernel(c,"rope_values",&status,err,cap);
    if(!status) {
      I rc=0,t=tokens,d=width,r=rd,o=offset,l=layout,b=inverse; UL total=count;
      ARG(kernel,0,x->memory); ARG(kernel,1,table->memory); ARG(kernel,2,y->memory);
      ARG(kernel,3,total); ARG(kernel,4,t); ARG(kernel,5,d); ARG(kernel,6,r);
      ARG(kernel,7,o); ARG(kernel,8,l); ARG(kernel,9,b);
      status=native(rc,"clSetKernelArg(RoPE)",err,cap);
      if(!status) status=execute(c,kernel,1,&count,NULL,err,cap);
    }
  }
  if(kernel) c->api.release_kernel(kernel);
  if(status && y) free_locked(y); else *out=y;
  pthread_mutex_unlock(&c->lock); return status;
}
