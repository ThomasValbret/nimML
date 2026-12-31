/* Included once by bridge.c, after context and status helpers.
 * Cache entries hold only cl_mem and exact payload size: no logical buffer
 * references or ref-count cycle. All transitions hold the context mutex,
 * except final disposal. Published outputs are fully overwritten by
 * synchronous commands before becoming visible. */
static void cache_add(nml_cl_context *c,uint64_t *field,uint64_t n) {
  if (n>UINT64_MAX-*field) {
    *field=UINT64_MAX; c->cache_stats.counter_overflow=1;
  } else *field+=n;
}
static void cache_peak(nml_cl_context *c) {
  uint64_t reserved=(uint64_t)(c->used+c->cached_bytes);
  if (reserved>c->cache_stats.peak_reserved_bytes)
    c->cache_stats.peak_reserved_bytes=reserved;
}
static I cache_release_memory(nml_cl_context *c,H memory) {
  cache_add(c,&c->cache_stats.release_calls,1);
  I rc=c->api.release_buffer(memory);
  if (rc) {
    cache_add(c,&c->cache_stats.release_errors,1);
    /* Cannot know what a failing driver reclaimed. Never retry that handle. */
    c->cache_stats.blocked=1; c->cache_limit=0;
  }
  return rc;
}
static I cache_evict_first(nml_cl_context *c) {
  CacheEntry entry=c->cache[0];
  --c->cache_count;
  memmove(c->cache,c->cache+1,c->cache_count*sizeof(CacheEntry));
  c->cached_bytes-=entry.bytes;
  cache_add(c,&c->cache_stats.evictions,1);
  return cache_release_memory(c,entry.memory);
}
static I cache_clear(nml_cl_context *c) {
  I first=0;
  while (c->cache_count) {
    I rc=cache_evict_first(c);
    if (!first && rc) first=rc;
  }
  return first;
}
static void cache_block(nml_cl_context *c) {
  /* Failed command: completion cannot be proved. Preserve the operation
   * error and do not recycle current or future storage. */
  c->cache_stats.blocked=1; c->cache_limit=0;
  cache_clear(c);
}
static H cache_take(nml_cl_context *c,size_t bytes) {
  if (!c->cache_limit || c->cache_stats.blocked) return NULL;
  /* Newest exact match; oldest entry evicted first otherwise. */
  for (size_t n=c->cache_count;n>0;--n) {
    size_t i=n-1;
    if (c->cache[i].bytes==bytes) {
      H memory=c->cache[i].memory;
      --c->cache_count;
      memmove(c->cache+i,c->cache+i+1,(c->cache_count-i)*sizeof(CacheEntry));
      c->cached_bytes-=bytes;
      cache_add(c,&c->cache_stats.reuses,1);
      return memory;
    }
  }
  return NULL;
}
static I cache_make_room(nml_cl_context *c,size_t bytes) {
  /* Caller already checked live + requested against both bounds. */
  size_t room=SIZE_MAX-c->used-bytes;
  if (c->limit && c->limit-c->used-bytes<room)
    room=c->limit-c->used-bytes;
  while (c->cached_bytes>room) {
    I rc=cache_evict_first(c);
    if (rc) { cache_clear(c); return rc; }
  }
  return 0;
}
static H cache_create_once(nml_cl_context *c,size_t bytes,I *rc) {
  cache_add(c,&c->cache_stats.create_calls,1);
  H memory=c->api.buffer(c->context,1,bytes,NULL,rc);
  if (*rc || !memory) {
    if (memory && cache_release_memory(c,memory)) cache_clear(c);
    if (!*rc) *rc=-4;
    return NULL;
  }
  cache_add(c,&c->cache_stats.native_creates,1);
  return memory;
}
static H cache_create(nml_cl_context *c,size_t bytes,I *rc) {
  H memory=cache_create_once(c,bytes,rc);
  /* Driver memory pressure may occur below the explicit budget. Retry
   * memory-only errors once after dropping all idle buffers. */
  if (!memory && (*rc==-4 || *rc==-5 || *rc==-6) && c->cache_count) {
    I dropped=cache_clear(c);
    if (dropped) { *rc=dropped; return NULL; }
    memory=cache_create_once(c,bytes,rc);
  }
  return memory;
}
static void cache_put(nml_cl_context *c,H memory,size_t bytes) {
  if (!c->closed && !c->cache_stats.blocked && c->cache_limit &&
      bytes<=c->cache_limit) {
    while (c->cache_count==NML_CL_CACHE_SLOTS ||
           c->cached_bytes>c->cache_limit-bytes) {
      if (cache_evict_first(c)) { cache_clear(c); break; }
    }
    if (!c->cache_stats.blocked) {
      c->cache[c->cache_count++]=(CacheEntry){memory,bytes};
      c->cached_bytes+=bytes;
      return;
    }
  }
  if (cache_release_memory(c,memory)) cache_clear(c);
}
int nml_cl_cache_set_limit(nml_cl_context *c,size_t bytes,char *err,size_t cap) {
  if (!c) return fail(err,cap,NML_CL_INVALID,"Nil OpenCL cache context");
  pthread_mutex_lock(&c->lock);
  int status=0;
  if (c->closed || (bytes && c->cache_stats.blocked))
    status=fail(err,cap,NML_CL_INVALID,"OpenCL cache context closed or reuse blocked");
  else {
    c->cache_limit=bytes;
    while (c->cached_bytes>bytes) {
      I rc=cache_evict_first(c);
      if (rc) {
        cache_clear(c);
        status=native(rc,"OpenCL cache release",err,cap);
        break;
      }
    }
  }
  pthread_mutex_unlock(&c->lock); return status;
}
int nml_cl_cache_trim(nml_cl_context *c,char *err,size_t cap) {
  if (!c) return fail(err,cap,NML_CL_INVALID,"Nil OpenCL cache context");
  pthread_mutex_lock(&c->lock);
  int status=c->closed?fail(err,cap,NML_CL_INVALID,"OpenCL cache context closed"):
    native(cache_clear(c),"OpenCL cache trim",err,cap);
  pthread_mutex_unlock(&c->lock); return status;
}
int nml_cl_cache_get(nml_cl_context *c,nml_cl_cache_stats *out,char *err,size_t cap) {
  if (!out) return fail(err,cap,NML_CL_INVALID,"Nil OpenCL cache stats");
  memset(out,0,sizeof(*out));
  if (!c) return fail(err,cap,NML_CL_INVALID,"Nil OpenCL cache context");
  pthread_mutex_lock(&c->lock);
  int status=0;
  if (c->closed) status=fail(err,cap,NML_CL_INVALID,"OpenCL cache context closed");
  else {
    *out=c->cache_stats;
    out->limit_bytes=(uint64_t)c->cache_limit;
    out->cached_bytes=(uint64_t)c->cached_bytes;
    out->cached_buffers=(uint64_t)c->cache_count;
    out->live_bytes=(uint64_t)c->used;
    out->reserved_bytes=(uint64_t)(c->used+c->cached_bytes);
  }
  pthread_mutex_unlock(&c->lock); return status;
}
