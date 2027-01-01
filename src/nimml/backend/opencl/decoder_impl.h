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
    kernel=decoder_kernel_get(c,"decoder_head_layout",&status,err,cap);
    if(!status) {
      I rc=0,t=tokens,h=heads,d=width,u=unpack; UL total=count;
      ARG(kernel,0,x->memory); ARG(kernel,1,y->memory); ARG(kernel,2,total);
      ARG(kernel,3,t); ARG(kernel,4,h); ARG(kernel,5,d); ARG(kernel,6,u);
      status=native(rc,"clSetKernelArg(head layout)",err,cap);
      if(!status) status=execute(c,kernel,1,&count,NULL,err,cap);
    }
  }
  decoder_kernel_done(c,kernel,status);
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
    kernel=decoder_kernel_get(c,"decoder_swiglu",&status,err,cap);
    if(!status) {
      I rc=0; UL total=gate->count;
      ARG(kernel,0,gate->memory); ARG(kernel,1,up->memory);
      ARG(kernel,2,y->memory); ARG(kernel,3,total);
      status=native(rc,"clSetKernelArg(SwiGLU)",err,cap);
      if(!status) status=execute(c,kernel,1,&gate->count,NULL,err,cap);
    }
  }
  decoder_kernel_done(c,kernel,status);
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
    kernel=decoder_kernel_get(c,"decoder_embedding",&status,err,cap);
    if(!status) {
      I rc=0,n=vocab,d=width; UL total=count;
      ARG(kernel,0,ids->memory); ARG(kernel,1,weight->memory);
      ARG(kernel,2,y->memory); ARG(kernel,3,total); ARG(kernel,4,n); ARG(kernel,5,d);
      status=native(rc,"clSetKernelArg(embedding)",err,cap);
      if(!status) status=execute(c,kernel,1,&count,NULL,err,cap);
    }
  }
  decoder_kernel_done(c,kernel,status);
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
    kernel=decoder_kernel_get(c,"decoder_greedy_last",&status,err,cap);
    if(!status) {
      I rc=0,b=batch,t=tokens,v=vocab; size_t global=(size_t)batch;
      ARG(kernel,0,x->memory); ARG(kernel,1,y->memory); ARG(kernel,2,b);
      ARG(kernel,3,t); ARG(kernel,4,v);
      status=native(rc,"clSetKernelArg(greedy)",err,cap);
      if(!status) status=execute(c,kernel,1,&global,NULL,err,cap);
    }
  }
  decoder_kernel_done(c,kernel,status);
  if(status && y) free_locked(y); else *out=y;
  pthread_mutex_unlock(&c->lock); return status;
}

/* Check geometry independently of the Nim shape metadata. */
static int decoder_fused_weight(nml_cl_buffer *x,nml_cl_buffer *w,int inner,int cols) {
  size_t count=0;
  return w && w->owner==x->owner && product(inner,cols,&count) && w->count==count;
}
static int decoder_qkv_impl(nml_cl_buffer *x,nml_cl_buffer *wq,nml_cl_buffer *wk,
    nml_cl_buffer *wv,nml_cl_buffer *rope,int batch,int tokens,int hq,int hkv,
    int width,int positions,int offset,int vector4,nml_cl_buffer **out_q,nml_cl_buffer **out_k,
    nml_cl_buffer **out_v,char *err,size_t cap) {
  if(!out_q || !out_k || !out_v || out_q==out_k || out_q==out_v || out_k==out_v)
    return fail(err,cap,NML_CL_INVALID,"Distinct fused QKV outputs required");
  *out_q=NULL; *out_k=NULL; *out_v=NULL;
  size_t rows=0,qr=0,kr=0,qc=0,kc=0;
  if(!x || !rope || x->owner!=rope->owner ||
     batch<=0 || tokens<=0 || !product(batch,tokens,&rows) || rows>=8 ||
     hq<=0 || hkv<=0 || hq%hkv || width<=0 || width%2 ||
     hq>INT_MAX/width || hkv>INT_MAX/width || positions<=0 ||
     offset<0 || offset>positions || tokens>positions-offset ||
     !attn_count(batch,hq,tokens,width,&qr,&qc) ||
     !attn_count(batch,hkv,tokens,width,&kr,&kc) || x->count!=qc)
    return fail(err,cap,NML_CL_INVALID,"Invalid fused QKV geometry");
  int inner=hq*width,kv_width=hkv*width;
  if(!decoder_fused_weight(x,wq,inner,inner) ||
     !decoder_fused_weight(x,wk,inner,kv_width) ||
     !decoder_fused_weight(x,wv,inner,kv_width) ||
     !decoder_fused_weight(x,rope,positions,width))
    return fail(err,cap,NML_CL_INVALID,"Invalid fused QKV weight or table");
  nml_cl_context *c=x->owner;
  pthread_mutex_lock(&c->lock);
  int status=live(c,err,cap);
  nml_cl_buffer *q=NULL,*k=NULL,*v=NULL; H kernel=NULL;
  if(!status) status=allocate(c,qc,&q,err,cap);
  if(!status) status=allocate(c,kc,&k,err,cap);
  if(!status) status=allocate(c,kc,&v,err,cap);
  if(!status) {
    /* Each group of four pairs must fit within a single half-head. */
    vector4=vector4 && width%8==0;
    kernel=decoder_kernel_get(c,vector4?"decoder_fused_qkv4":"decoder_fused_qkv",&status,err,cap);
    if(!status) {
      I rc=0,t=tokens,h=hq,kh=hkv,d=width,m=inner,n=kv_width,o=offset;
      size_t lanes=vector4?4:1;
      UL qp=qc/2/lanes,kp=kc/2/lanes,vc=kc/lanes;
      size_t global=qc/2/lanes+kc/2/lanes+kc/lanes;
      ARG(kernel,0,x->memory); ARG(kernel,1,wq->memory); ARG(kernel,2,wk->memory);
      ARG(kernel,3,wv->memory); ARG(kernel,4,rope->memory);
      ARG(kernel,5,q->memory); ARG(kernel,6,k->memory); ARG(kernel,7,v->memory);
      ARG(kernel,8,qp); ARG(kernel,9,kp); ARG(kernel,10,vc);
      ARG(kernel,11,t); ARG(kernel,12,h); ARG(kernel,13,kh); ARG(kernel,14,d);
      ARG(kernel,15,m); ARG(kernel,16,n); ARG(kernel,17,o);
      status=native(rc,"clSetKernelArg(fused QKV)",err,cap);
      if(!status) status=execute(c,kernel,1,&global,NULL,err,cap);
    }
  }
  decoder_kernel_done(c,kernel,status);
  if(status) {
    if(q) free_locked(q);
    if(k) free_locked(k);
    if(v) free_locked(v);
  } else { *out_q=q; *out_k=k; *out_v=v; }
  pthread_mutex_unlock(&c->lock); return status;
}
int nml_cl_decoder_qkv(nml_cl_buffer *x,nml_cl_buffer *wq,nml_cl_buffer *wk,
    nml_cl_buffer *wv,nml_cl_buffer *rope,int batch,int tokens,int hq,int hkv,
    int width,int positions,int offset,nml_cl_buffer **q,nml_cl_buffer **k,
    nml_cl_buffer **v,char *err,size_t cap) {
  return decoder_qkv_impl(x,wq,wk,wv,rope,batch,tokens,hq,hkv,width,positions,offset,0,q,k,v,err,cap);
}
int nml_cl_decoder_qkv4(nml_cl_buffer *x,nml_cl_buffer *wq,nml_cl_buffer *wk,
    nml_cl_buffer *wv,nml_cl_buffer *rope,int batch,int tokens,int hq,int hkv,
    int width,int positions,int offset,nml_cl_buffer **q,nml_cl_buffer **k,
    nml_cl_buffer **v,char *err,size_t cap) {
  return decoder_qkv_impl(x,wq,wk,wv,rope,batch,tokens,hq,hkv,width,positions,offset,1,q,k,v,err,cap);
}
static int decoder_gate_impl(nml_cl_buffer *x,nml_cl_buffer *gate,nml_cl_buffer *up,
    int rows,int inner,int hidden,int vector4,nml_cl_buffer **out,char *err,size_t cap) {
  if(!out) return fail(err,cap,NML_CL_INVALID,"Nil fused gate output");
  *out=NULL; size_t xc=0,count=0;
  if(!x || rows<=0 || rows>=8 || inner<=0 || hidden<=0 ||
     !product(rows,inner,&xc) || xc!=x->count || !product(rows,hidden,&count) ||
     !decoder_fused_weight(x,gate,inner,hidden) ||
     !decoder_fused_weight(x,up,inner,hidden))
    return fail(err,cap,NML_CL_INVALID,"Invalid fused Gate/Up geometry or context");
  nml_cl_context *c=x->owner;
  pthread_mutex_lock(&c->lock);
  int status=live(c,err,cap); nml_cl_buffer *y=NULL; H kernel=NULL;
  if(!status) status=allocate(c,count,&y,err,cap);
  if(!status) {
    vector4=vector4 && hidden%4==0;
    kernel=decoder_kernel_get(c,vector4?"decoder_fused_gate4":"decoder_fused_gate",&status,err,cap);
    if(!status) {
      size_t global=vector4?count/4:count;
      I rc=0,d=inner,f=hidden; UL total=global;
      ARG(kernel,0,x->memory); ARG(kernel,1,gate->memory); ARG(kernel,2,up->memory);
      ARG(kernel,3,y->memory); ARG(kernel,4,total); ARG(kernel,5,d); ARG(kernel,6,f);
      status=native(rc,"clSetKernelArg(fused Gate/Up)",err,cap);
      if(!status) status=execute(c,kernel,1,&global,NULL,err,cap);
    }
  }
  decoder_kernel_done(c,kernel,status);
  if(status && y) free_locked(y); else *out=y;
  pthread_mutex_unlock(&c->lock); return status;
}

int nml_cl_decoder_gate_up(nml_cl_buffer *x,nml_cl_buffer *gate,nml_cl_buffer *up,
    int rows,int inner,int hidden,nml_cl_buffer **out,char *err,size_t cap) {
  return decoder_gate_impl(x,gate,up,rows,inner,hidden,0,out,err,cap);
}
int nml_cl_decoder_gate_up4(nml_cl_buffer *x,nml_cl_buffer *gate,nml_cl_buffer *up,
    int rows,int inner,int hidden,nml_cl_buffer **out,char *err,size_t cap) {
  return decoder_gate_impl(x,gate,up,rows,inner,hidden,1,out,err,cap);
}

static int decoder_prefill_matmul_impl(nml_cl_buffer *a,nml_cl_buffer *b,
    int rows,int inner,int cols,int wide,nml_cl_buffer **out,char *err,size_t cap) {
  if(!out) return fail(err,cap,NML_CL_INVALID,"Nil prefill projection output");
  *out=NULL;
  size_t ac=0,bc=0,oc=0;
  if(!a || !b || a->owner!=b->owner ||
     !product(rows,inner,&ac) || !product(inner,cols,&bc) ||
     !product(rows,cols,&oc) || a->count!=ac || b->count!=bc)
    return fail(err,cap,NML_CL_INVALID,"Invalid prefill projection geometry");
  /* Keep the established zero/small-row behavior and small output widths. */
  if(rows<8 || inner<1 || cols<8)
    return nml_cl_matmul(a,b,rows,inner,cols,out,err,cap);
  nml_cl_context *c=a->owner;
  pthread_mutex_lock(&c->lock);
  int status=live(c,err,cap);
  nml_cl_buffer *y=NULL; H kernel=NULL;
  if(!status) status=allocate(c,oc,&y,err,cap);
  if(!status) {
    wide=wide && c->cpu_test && rows>=16 && cols>=16 && inner>=32 &&
         rows%8==0 && cols%8==0;
    kernel=decoder_kernel_get(c,wide?"decoder_prefill_gemm8":"decoder_prefill_gemm4",&status,err,cap);
    if(!status) {
      I rc=0,m=rows,k=inner,n=cols,pad=c->tiled;
      ARG(kernel,0,a->memory); ARG(kernel,1,b->memory); ARG(kernel,2,y->memory);
      ARG(kernel,3,m); ARG(kernel,4,k); ARG(kernel,5,n); ARG(kernel,6,pad);
      size_t block=wide?8u:4u;
      size_t global[2]={((size_t)cols+block-1)/block,((size_t)rows+block-1)/block};
      status=native(rc,"clSetKernelArg(prefill GEMM)",err,cap);
      if(!status) status=execute(c,kernel,2,global,NULL,err,cap);
    }
  }
  decoder_kernel_done(c,kernel,status);
  if(status && y) free_locked(y); else *out=y;
  pthread_mutex_unlock(&c->lock); return status;
}

int nml_cl_decoder_prefill_matmul(nml_cl_buffer *a,nml_cl_buffer *b,
    int rows,int inner,int cols,nml_cl_buffer **out,char *err,size_t cap) {
  return decoder_prefill_matmul_impl(a,b,rows,inner,cols,0,out,err,cap);
}
int nml_cl_decoder_prefill_matmul8(nml_cl_buffer *a,nml_cl_buffer *b,
    int rows,int inner,int cols,nml_cl_buffer **out,char *err,size_t cap) {
  return decoder_prefill_matmul_impl(a,b,rows,inner,cols,1,out,err,cap);
}

int nml_cl_decoder_small_matmul4(nml_cl_buffer *a,nml_cl_buffer *b,
    int rows,int inner,int cols,nml_cl_buffer **out,char *err,size_t cap) {
  if(!out) return fail(err,cap,NML_CL_INVALID,"Nil small projection output");
  *out=NULL; size_t ac=0,bc=0,oc=0;
  if(!a || !b || a->owner!=b->owner || !product(rows,inner,&ac) ||
     !product(inner,cols,&bc) || !product(rows,cols,&oc) ||
     a->count!=ac || b->count!=bc)
    return fail(err,cap,NML_CL_INVALID,"Invalid small projection geometry");
  if(rows<1 || rows>=8 || inner<1 || cols<4 || cols%4)
    return nml_cl_matmul(a,b,rows,inner,cols,out,err,cap);
  nml_cl_context *c=a->owner;
  pthread_mutex_lock(&c->lock);
  int status=live(c,err,cap);
  nml_cl_buffer *y=NULL; H kernel=NULL;
  if(!status) status=allocate(c,oc,&y,err,cap);
  if(!status) {
    kernel=decoder_kernel_get(c,"decoder_small_gemm4",&status,err,cap);
    if(!status) {
      I rc=0,m=rows,k=inner,n=cols;
      size_t global[2]={(size_t)cols/4,(size_t)rows};
      ARG(kernel,0,a->memory); ARG(kernel,1,b->memory); ARG(kernel,2,y->memory);
      ARG(kernel,3,m); ARG(kernel,4,k); ARG(kernel,5,n);
      status=native(rc,"clSetKernelArg(small GEMM4)",err,cap);
      if(!status) status=execute(c,kernel,2,global,NULL,err,cap);
    }
  }
  decoder_kernel_done(c,kernel,status);
  if(status && y) free_locked(y); else *out=y;
  pthread_mutex_unlock(&c->lock); return status;
}

int nml_cl_decoder_residual(nml_cl_buffer *a,nml_cl_buffer *b,nml_cl_buffer *skip,
    int rows,int inner,int cols,nml_cl_buffer **out,char *err,size_t cap) {
  if(!out) return fail(err,cap,NML_CL_INVALID,"Nil fused residual output");
  *out=NULL; size_t ac=0,bc=0,oc=0;
  if(!a || !b || !skip || a->owner!=b->owner || a->owner!=skip->owner ||
     rows<1 || rows>=8 || inner<1 || cols<1 ||
     !product(rows,inner,&ac) || !product(inner,cols,&bc) ||
     !product(rows,cols,&oc) || a->count!=ac || b->count!=bc || skip->count!=oc)
    return fail(err,cap,NML_CL_INVALID,"Invalid fused residual geometry or context");
  nml_cl_context *c=a->owner;
  pthread_mutex_lock(&c->lock);
  int status=live(c,err,cap);
  nml_cl_buffer *y=NULL; H kernel=NULL;
  if(!status) status=allocate(c,oc,&y,err,cap);
  if(!status) {
    kernel=decoder_kernel_get(c,"decoder_residual_projection",&status,err,cap);
    if(!status) {
      I rc=0,m=rows,k=inner,n=cols,vec=(cols%4==0);
      size_t global[2]={(size_t)cols/(vec?4u:1u),(size_t)rows};
      ARG(kernel,0,a->memory); ARG(kernel,1,b->memory); ARG(kernel,2,skip->memory);
      ARG(kernel,3,y->memory); ARG(kernel,4,m); ARG(kernel,5,k); ARG(kernel,6,n);
      ARG(kernel,7,vec);
      status=native(rc,"clSetKernelArg(fused residual)",err,cap);
      if(!status) status=execute(c,kernel,2,global,NULL,err,cap);
    }
  }
  decoder_kernel_done(c,kernel,status);
  if(status && y) free_locked(y); else *out=y;
  pthread_mutex_unlock(&c->lock); return status;
}
