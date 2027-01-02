/* Included in bridge.c, sharing its checked allocator and queue lock. */
#include "attention.h"
static int attn_count(int batch,int heads,int tokens,int width,size_t *rows,size_t *count) {
  if(!batch || !tokens) { *rows=0; *count=0; return 1; }
  size_t n=(size_t)batch;
  const int dims[]={heads,tokens,width};
  for(int i=0;i<3;++i) {
    if(n>SIZE_MAX/(size_t)dims[i]) return 0;
    n*=(size_t)dims[i];
    if(i==1) *rows=n;
  }
  if(n>SIZE_MAX/sizeof(float)) return 0;
  *count=n; return 1;
}
static int attn_geometry(nml_cl_buffer *q,nml_cl_buffer *k,nml_cl_buffer *v,
    const nml_cl_attention_spec *s,size_t *qr,size_t *kr) {
  if(!q || !k || !v || !s || q->owner!=k->owner || q->owner!=v->owner ||
     s->batch<0 || s->query_heads<=0 || s->kv_heads<=0 ||
     s->query_heads%s->kv_heads || s->queries<0 || s->keys<0 || s->width<=0 ||
     (s->queries && !s->keys) || (s->causal!=0 && s->causal!=1) ||
     s->query_offset<0 || (!s->causal && s->query_offset!=0) ||
     !isfinite(s->scale) || s->scale<=0.0f ||
     (s->causal && (s->query_offset>s->keys || s->queries>s->keys-s->query_offset)))
    return 0;
  size_t qc,kc;
  return attn_count(s->batch,s->query_heads,s->queries,s->width,qr,&qc) &&
         attn_count(s->batch,s->kv_heads,s->keys,s->width,kr,&kc) &&
         qc==q->count && kc==k->count && kc==v->count &&
         *qr<=SIZE_MAX/(2*sizeof(float));
}
static H attn_kernel_named(nml_cl_context *c,const char *name,int *status,char *err,size_t cap) {
  I rc=0; H kernel=c->api.kernel(c->program,name,&rc);
  if(rc || !kernel) {
    if(kernel) c->api.release_kernel(kernel);
    *status=native(rc?rc:-48,"clCreateKernel(attention)",err,cap);
    return NULL;
  }
  return kernel;
}
static H attn_kernel(nml_cl_context *c,int *status,char *err,size_t cap) {
  return attn_kernel_named(c,"attention_rows",status,err,cap);
}
/* Called only after geometry validation; no overflow in the cutoff test.
 * Mode 0: historical two-stage forward; 1: small-row fusion; 2: bounded
 * prefill score reuse; 3: vectorized scores and values. Modes 1 and 2
 * remain available for isolated comparisons. */
static int attn_forward_mode(nml_cl_context *c,const nml_cl_attention_spec *s,int requested) {
  if(!requested || !s->batch || !s->queries) return 0;
  if(requested>=2 && !c->cpu_test) return 0;
  if(s->queries<=7/s->batch) return 1;
  if(requested>=2 && s->keys>=8 && s->keys<=NML_CL_PREFILL_SCORE_LIMIT &&
      s->width<=NML_CL_PREFILL_WIDTH_LIMIT)
    return requested==3 && s->width>=8?3:2;
  return 0;
}
static const char *attn_forward_name(int mode) {
  return mode==3?"attention_prefill_scores4":
         mode==2?"attention_prefill_scores":"attention_fused_forward";
}
static int attn_fused_run(nml_cl_context *c,H kernel,nml_cl_buffer *q,
    nml_cl_buffer *k,nml_cl_buffer *v,nml_cl_buffer *y,
    const nml_cl_attention_spec *s,size_t qr,int key_stride,char *err,size_t cap) {
  I rc=0,hq=s->query_heads,hkv=s->kv_heads,tq=s->queries,tk=s->keys,d=s->width,
    causal=s->causal,offset=s->query_offset,stride=key_stride;
  UL qrows=qr; float scale=s->scale;
  ARG(kernel,0,q->memory); ARG(kernel,1,k->memory); ARG(kernel,2,v->memory);
  ARG(kernel,3,y->memory); ARG(kernel,4,qrows);
  ARG(kernel,5,hq); ARG(kernel,6,hkv); ARG(kernel,7,tq); ARG(kernel,8,tk);
  ARG(kernel,9,d); ARG(kernel,10,causal); ARG(kernel,11,offset);
  ARG(kernel,12,scale); ARG(kernel,13,stride);
  int status=native(rc,"clSetKernelArg(fused attention)",err,cap);
  return status?status:execute(c,kernel,1,&qr,NULL,err,cap);
}
static int attn_run(nml_cl_context *c,H kernel,nml_cl_buffer *q,nml_cl_buffer *k,
    nml_cl_buffer *v,nml_cl_buffer *g,nml_cl_buffer *stats,nml_cl_buffer *delta,
    nml_cl_buffer *a,nml_cl_buffer *b,const nml_cl_attention_spec *s,
    size_t qr,size_t kr,int key_stride,int op,char *err,size_t cap) {
  I rc=0,hq=s->query_heads,hkv=s->kv_heads,tq=s->queries,tk=s->keys,d=s->width,
    causal=s->causal,offset=s->query_offset,operation=op;
  UL qrows=qr,krows=kr;
  float scale=s->scale;
  H gm=g?g->memory:q->memory, dm=delta?delta->memory:stats->memory;
  H am=a?a->memory:stats->memory,bm=b?b->memory:am;
  ARG(kernel,0,q->memory); ARG(kernel,1,k->memory); ARG(kernel,2,v->memory);
  ARG(kernel,3,gm); ARG(kernel,4,stats->memory); ARG(kernel,5,dm);
  ARG(kernel,6,am); ARG(kernel,7,bm); ARG(kernel,8,qrows); ARG(kernel,9,krows);
  ARG(kernel,10,hq); ARG(kernel,11,hkv); ARG(kernel,12,tq); ARG(kernel,13,tk);
  ARG(kernel,14,d); ARG(kernel,15,causal); ARG(kernel,16,offset);
  ARG(kernel,17,scale); ARG(kernel,18,operation);
  I stride=key_stride; ARG(kernel,19,stride);
  int status=native(rc,"clSetKernelArg(attention)",err,cap);
  size_t global=op==3?kr:qr;
  return status?status:execute(c,kernel,1,&global,NULL,err,cap);
}
static int attn_zero(nml_cl_context *c,nml_cl_buffer *x,char *err,size_t cap) {
  if(!x->count) return 0;
  H kernel=c->kernels[2]; UL count=x->count; I rc=0;
  ARG(kernel,0,x->memory); ARG(kernel,1,count);
  int status=native(rc,"clSetKernelArg(empty attention gradient)",err,cap);
  return status?status:execute(c,kernel,1,&x->count,NULL,err,cap);
}
static int attention_forward_impl(nml_cl_buffer *q,nml_cl_buffer *k,nml_cl_buffer *v,
    const nml_cl_attention_spec *s,int fuse,nml_cl_buffer **out,char *err,size_t cap) {
  if(!out) return fail(err,cap,NML_CL_INVALID,"Nil attention output");
  *out=NULL; size_t qr=0,kr=0;
  if(!attn_geometry(q,k,v,s,&qr,&kr))
    return fail(err,cap,NML_CL_INVALID,"Invalid attention geometry or context");
  nml_cl_context *c=q->owner;
  pthread_mutex_lock(&c->lock);
  int status=live(c,err,cap); nml_cl_buffer *y=NULL,*stats=NULL; H kernel=NULL;
  fuse=attn_forward_mode(c,s,fuse);
  if(!status) status=allocate(c,q->count,&y,err,cap);
  if(!status && qr && !fuse) status=allocate(c,2*qr,&stats,err,cap);
  if(!status && qr) {
    if(fuse) {
      kernel=decoder_kernel_get(c,attn_forward_name(fuse),&status,err,cap);
      if(!status) status=attn_fused_run(c,kernel,q,k,v,y,s,qr,s->keys,err,cap);
    } else {
      kernel=attn_kernel(c,&status,err,cap);
      if(!status) status=attn_run(c,kernel,q,k,v,NULL,stats,NULL,NULL,NULL,s,qr,kr,s->keys,0,err,cap);
      if(!status) status=attn_run(c,kernel,q,k,v,NULL,stats,NULL,y,NULL,s,qr,kr,s->keys,1,err,cap);
    }
  }
  if(fuse) decoder_kernel_done(c,kernel,status);
  else if(kernel) c->api.release_kernel(kernel);
  if(stats) free_locked(stats);
  if(status && y) free_locked(y); else *out=y;
  pthread_mutex_unlock(&c->lock); return status;
}
int nml_cl_attention(nml_cl_buffer *q,nml_cl_buffer *k,nml_cl_buffer *v,
    const nml_cl_attention_spec *s,nml_cl_buffer **out,char *err,size_t cap) {
  return attention_forward_impl(q,k,v,s,0,out,err,cap);
}
int nml_cl_decoder_attention(nml_cl_buffer *q,nml_cl_buffer *k,nml_cl_buffer *v,
    const nml_cl_attention_spec *s,nml_cl_buffer **out,char *err,size_t cap) {
  return attention_forward_impl(q,k,v,s,1,out,err,cap);
}
int nml_cl_decoder_prefill_attention(nml_cl_buffer *q,nml_cl_buffer *k,nml_cl_buffer *v,
    const nml_cl_attention_spec *s,nml_cl_buffer **out,char *err,size_t cap) {
  return attention_forward_impl(q,k,v,s,2,out,err,cap);
}
int nml_cl_decoder_prefill_attention4(nml_cl_buffer *q,nml_cl_buffer *k,nml_cl_buffer *v,
    const nml_cl_attention_spec *s,nml_cl_buffer **out,char *err,size_t cap) {
  return attention_forward_impl(q,k,v,s,3,out,err,cap);
}
int nml_cl_attention_backward(nml_cl_buffer *q,nml_cl_buffer *k,nml_cl_buffer *v,
    nml_cl_buffer *g,const nml_cl_attention_spec *s,
    nml_cl_buffer **out_q,nml_cl_buffer **out_k,nml_cl_buffer **out_v,char *err,size_t cap) {
  if(!out_q || !out_k || !out_v || out_q==out_k || out_q==out_v || out_k==out_v)
    return fail(err,cap,NML_CL_INVALID,"Attention requires distinct gradient outputs");
  *out_q=NULL; *out_k=NULL; *out_v=NULL; size_t qr=0,kr=0;
  if(!attn_geometry(q,k,v,s,&qr,&kr) || !g || g->owner!=q->owner || g->count!=q->count)
    return fail(err,cap,NML_CL_INVALID,"Invalid attention gradient geometry or context");
  nml_cl_context *c=q->owner;
  pthread_mutex_lock(&c->lock);
  int status=live(c,err,cap);
  nml_cl_buffer *dq=NULL,*dk=NULL,*dv=NULL,*stats=NULL,*delta=NULL; H kernel=NULL;
  if(!status) status=allocate(c,q->count,&dq,err,cap);
  if(!status) status=allocate(c,k->count,&dk,err,cap);
  if(!status) status=allocate(c,v->count,&dv,err,cap);
  if(!status && qr) status=allocate(c,2*qr,&stats,err,cap);
  if(!status && qr) status=allocate(c,qr,&delta,err,cap);
  if(!status && qr) {
    kernel=attn_kernel(c,&status,err,cap);
    if(!status) status=attn_run(c,kernel,q,k,v,g,stats,delta,NULL,NULL,s,qr,kr,s->keys,0,err,cap);
    if(!status) status=attn_run(c,kernel,q,k,v,g,stats,delta,dq,NULL,s,qr,kr,s->keys,2,err,cap);
    if(!status) status=attn_run(c,kernel,q,k,v,g,stats,delta,dk,dv,s,qr,kr,s->keys,3,err,cap);
  } else if(!status) {
    /* Empty query rows can have nonempty KV; fully initialize both outputs. */
    status=attn_zero(c,dk,err,cap);
    if(!status) status=attn_zero(c,dv,err,cap);
  }
  if(kernel) c->api.release_kernel(kernel);
  if(delta) free_locked(delta);
  if(stats) free_locked(stats);
  if(status) {
    if(dq) free_locked(dq);
    if(dk) free_locked(dk);
    if(dv) free_locked(dv);
  } else { *out_q=dq; *out_k=dk; *out_v=dv; }
  pthread_mutex_unlock(&c->lock); return status;
}
