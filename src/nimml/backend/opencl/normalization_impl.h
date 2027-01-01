/* Included in bridge.c, sharing its checked allocator and queue lock. */
#include "normalization.h"
static int norm_geometry(nml_cl_buffer *x,int rows,int width,int mode) {
  size_t count=0;
  return x && width>0 && (mode==0 || mode==1) &&
    product(rows,width,&count) && count==x->count;
}
static int norm_operand(nml_cl_buffer *x,nml_cl_buffer *v,size_t count) {
  return v && v->owner==x->owner && v->count==count;
}
static H norm_kernel(nml_cl_context *c,const char *name,int *status,char *err,size_t cap) {
  I rc=0; H k=c->api.kernel(c->program,name,&rc);
  if(rc || !k) {
    if(k) c->api.release_kernel(k);
    *status=native(rc?rc:-48,"clCreateKernel(normalization)",err,cap);
    return NULL;
  }
  return k;
}
int nml_cl_norm_prepare(nml_cl_buffer *x,int rows,int width,int mode,float eps,
    nml_cl_buffer **out_z,nml_cl_buffer **out_inv,char *err,size_t cap) {
  if(!out_z || !out_inv || out_z==out_inv)
    return fail(err,cap,NML_CL_INVALID,"Normalization requires distinct output handles");
  *out_z=NULL; *out_inv=NULL;
  if(!norm_geometry(x,rows,width,mode) || !isfinite(eps) || eps<=0.0f)
    return fail(err,cap,NML_CL_INVALID,"Invalid normalization geometry or epsilon");
  nml_cl_context *c=x->owner;
  pthread_mutex_lock(&c->lock);
  int status=live(c,err,cap); nml_cl_buffer *z=NULL,*inv=NULL; H k=NULL;
  if(!status) status=allocate(c,x->count,&z,err,cap);
  if(!status) status=allocate(c,(size_t)rows,&inv,err,cap);
  if(!status && rows) {
    k=norm_kernel(c,"norm_prepare",&status,err,cap);
    if(!status) {
      I rc=0,nr=rows,nw=width,m=mode; size_t global=(size_t)rows;
      ARG(k,0,x->memory); ARG(k,1,z->memory); ARG(k,2,inv->memory);
      ARG(k,3,nr); ARG(k,4,nw); ARG(k,5,m); ARG(k,6,eps);
      status=native(rc,"clSetKernelArg(norm_prepare)",err,cap);
      if(!status) status=execute(c,k,1,&global,NULL,err,cap);
    }
  }
  if(k) c->api.release_kernel(k);
  if(status) { if(z) free_locked(z); if(inv) free_locked(inv); }
  else { *out_z=z; *out_inv=inv; }
  pthread_mutex_unlock(&c->lock); return status;
}
int nml_cl_norm_affine(nml_cl_buffer *z,nml_cl_buffer *scale,nml_cl_buffer *bias,
    int rows,int width,int mode,nml_cl_buffer **out,char *err,size_t cap) {
  if(!out) return fail(err,cap,NML_CL_INVALID,"Nil normalization output");
  *out=NULL;
  if(!norm_geometry(z,rows,width,mode) || !norm_operand(z,scale,(size_t)width) ||
      (mode==0 ? !norm_operand(z,bias,(size_t)width) : bias!=NULL))
    return fail(err,cap,NML_CL_INVALID,"Invalid normalization affine operands");
  nml_cl_context *c=z->owner;
  pthread_mutex_lock(&c->lock);
  int status=live(c,err,cap); nml_cl_buffer *y=NULL; H k=NULL;
  if(!status) status=allocate(c,z->count,&y,err,cap);
  if(!status && z->count) {
    k=norm_kernel(c,"norm_affine",&status,err,cap);
    if(!status) {
      I rc=0,nw=width,m=mode; UL count=z->count;
      H b=bias?bias->memory:scale->memory;
      ARG(k,0,z->memory); ARG(k,1,scale->memory); ARG(k,2,b); ARG(k,3,y->memory);
      ARG(k,4,count); ARG(k,5,nw); ARG(k,6,m);
      status=native(rc,"clSetKernelArg(norm_affine)",err,cap);
      if(!status) status=execute(c,k,1,&z->count,NULL,err,cap);
    }
  }
  if(k) c->api.release_kernel(k);
  if(status && y) free_locked(y); else *out=y;
  pthread_mutex_unlock(&c->lock); return status;
}
int nml_cl_norm_backward(nml_cl_buffer *z,nml_cl_buffer *inv,
    nml_cl_buffer *scale,nml_cl_buffer *upstream,int rows,int width,int mode,
    nml_cl_buffer **out_dx,nml_cl_buffer **out_ds,nml_cl_buffer **out_db,char *err,size_t cap) {
  if(!out_dx || !out_ds || !out_db || out_dx==out_ds || out_dx==out_db || out_ds==out_db)
    return fail(err,cap,NML_CL_INVALID,"Normalization requires distinct gradient outputs");
  *out_dx=NULL; *out_ds=NULL; *out_db=NULL;
  if(!norm_geometry(z,rows,width,mode) || !norm_operand(z,inv,(size_t)rows) ||
      !norm_operand(z,scale,(size_t)width) || !norm_operand(z,upstream,z->count))
    return fail(err,cap,NML_CL_INVALID,"Invalid normalization gradient operands");
  nml_cl_context *c=z->owner;
  pthread_mutex_lock(&c->lock);
  int status=live(c,err,cap); nml_cl_buffer *dx=NULL,*ds=NULL,*db=NULL; H k=NULL;
  if(!status) status=allocate(c,z->count,&dx,err,cap);
  if(!status) status=allocate(c,(size_t)width,&ds,err,cap);
  if(!status && mode==0) status=allocate(c,(size_t)width,&db,err,cap);
  if(!status && rows) {
    k=norm_kernel(c,"norm_dx",&status,err,cap);
    if(!status) {
      I rc=0,nr=rows,nw=width,m=mode; size_t global=(size_t)rows;
      ARG(k,0,z->memory); ARG(k,1,inv->memory); ARG(k,2,scale->memory);
      ARG(k,3,upstream->memory); ARG(k,4,dx->memory);
      ARG(k,5,nr); ARG(k,6,nw); ARG(k,7,m);
      status=native(rc,"clSetKernelArg(norm_dx)",err,cap);
      if(!status) status=execute(c,k,1,&global,NULL,err,cap);
    }
    if(k) c->api.release_kernel(k);
    k=NULL;
  }
  if(!status) {
    k=norm_kernel(c,"norm_params",&status,err,cap);
    if(!status) {
      I rc=0,nr=rows,nw=width,m=mode; size_t global=(size_t)width;
      /* Empty batches read neither z nor upstream. Bind valid placeholders. */
      H a=rows?z->memory:scale->memory,b=rows?upstream->memory:scale->memory;
      H d=db?db->memory:ds->memory;
      ARG(k,0,a); ARG(k,1,b); ARG(k,2,ds->memory); ARG(k,3,d);
      ARG(k,4,nr); ARG(k,5,nw); ARG(k,6,m);
      status=native(rc,"clSetKernelArg(norm_params)",err,cap);
      if(!status) status=execute(c,k,1,&global,NULL,err,cap);
    }
  }
  if(k) c->api.release_kernel(k);
  if(status) {
    if(dx) free_locked(dx);
    if(ds) free_locked(ds);
    if(db) free_locked(db);
  } else { *out_dx=dx; *out_ds=ds; *out_db=db; }
  pthread_mutex_unlock(&c->lock); return status;
}

int nml_cl_decoder_rms_affine(nml_cl_buffer *x,nml_cl_buffer *scale,
    int rows,int width,float eps,nml_cl_buffer **out,char *err,size_t cap) {
  if(!out) return fail(err,cap,NML_CL_INVALID,"Nil fused RMS output");
  *out=NULL;
  if(rows<1 || rows>=8 || width>NML_CL_RMS_FUSED_WIDTH ||
     !norm_geometry(x,rows,width,1) || !norm_operand(x,scale,(size_t)width) ||
     !isfinite(eps) || eps<=0.0f)
    return fail(err,cap,NML_CL_INVALID,"Invalid fused RMS geometry or epsilon");
  nml_cl_context *c=x->owner;
  pthread_mutex_lock(&c->lock);
  int status=live(c,err,cap);
  nml_cl_buffer *y=NULL; H k=NULL;
  if(!status) status=allocate(c,x->count,&y,err,cap);
  if(!status) {
    k=decoder_kernel_get(c,"decoder_rms_affine",&status,err,cap);
    if(!status) {
      I rc=0,nr=rows,nw=width; size_t global=(size_t)rows;
      ARG(k,0,x->memory); ARG(k,1,scale->memory); ARG(k,2,y->memory);
      ARG(k,3,nr); ARG(k,4,nw); ARG(k,5,eps);
      status=native(rc,"clSetKernelArg(fused RMS)",err,cap);
      if(!status) status=execute(c,k,1,&global,NULL,err,cap);
    }
  }
  decoder_kernel_done(c,k,status);
  if(status && y) free_locked(y); else *out=y;
  pthread_mutex_unlock(&c->lock); return status;
}
