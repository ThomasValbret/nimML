/* Included in bridge.c after checked status helpers. All writes hold the
 * existing context lock. No retained event list or allocation on the hot path. */
static void profile_add(nml_cl_context *c,uint64_t *field,uint64_t value) {
  if (value>UINT64_MAX-*field) { *field=UINT64_MAX; c->profile.counter_overflow=1; }
  else *field+=value;
}
static int load_profile_api(nml_cl_context *c,char *err,size_t cap) {
#define PROFILE_LOAD(field,name) do { \
  void *symbol=dlsym(c->api.lib,name); \
  if (!symbol) return fail(err,cap,NML_CL_UNAVAILABLE,"Profiling requires %s",name); \
  _Static_assert(sizeof(c->api.field)==sizeof(symbol),"profiling pointer ABI"); \
  memcpy(&c->api.field,&symbol,sizeof(symbol)); \
} while(0)
  PROFILE_LOAD(event_profile,"clGetEventProfilingInfo");
  PROFILE_LOAD(release_event,"clReleaseEvent");
#undef PROFILE_LOAD
  return 0;
}
static void profile_command(nml_cl_context *c,nml_cl_command_profile *group,
                            I status,H event,size_t bytes) {
  if (!c->profiling) return;
  profile_add(c,&group->commands,1);
  if (!status) {
    profile_add(c,&group->completed,1);
    profile_add(c,&group->bytes,(uint64_t)bytes);
    UL start=0,end=0; size_t ns=0,ne=0;
    I rc=event ? c->api.event_profile(event,0x1282,sizeof(start),&start,&ns) : -7;
    if (!rc) rc=c->api.event_profile(event,0x1283,sizeof(end),&end,&ne);
    if (rc || ns!=sizeof(start) || ne!=sizeof(end) || end<start) {
      profile_add(c,&group->timing_errors,1);
    } else {
      profile_add(c,&group->timed,1);
      profile_add(c,&group->device_ns,end-start);
    }
  }
  /* A failed enqueue/finish may still leave an event. Always release exactly
   * once. Instrumentation errors are observable but never mask compute status. */
  if (event && c->api.release_event(event))
    profile_add(c,&c->profile.event_release_errors,1);
}
int nml_cl_profile_get(nml_cl_context *c,nml_cl_profile *out,char *err,size_t cap) {
  if (!out) return fail(err,cap,NML_CL_INVALID,"Nil profile output");
  memset(out,0,sizeof(*out));
  if (!c) return fail(err,cap,NML_CL_INVALID,"Nil profile context");
  pthread_mutex_lock(&c->lock);
  int status=0;
  if (c->closed || !c->profiling)
    status=fail(err,cap,NML_CL_INVALID,"Profiling requires a live profiled context");
  else { *out=c->profile; out->live_bytes=(uint64_t)c->used; }
  pthread_mutex_unlock(&c->lock);
  return status;
}
int nml_cl_profile_reset(nml_cl_context *c,char *err,size_t cap) {
  if (!c) return fail(err,cap,NML_CL_INVALID,"Nil profile context");
  pthread_mutex_lock(&c->lock);
  int status=0;
  if (c->closed || !c->profiling) {
    status=fail(err,cap,NML_CL_INVALID,"Profiling requires a live profiled context");
  } else {
    uint64_t buffers=c->profile.live_buffers, resolution=c->profile.timer_resolution_ns;
    memset(&c->profile,0,sizeof(c->profile));
    c->profile.live_buffers=buffers;
    c->profile.live_bytes=c->profile.peak_bytes=(uint64_t)c->used;
    c->profile.timer_resolution_ns=resolution;
  }
  pthread_mutex_unlock(&c->lock);
  return status;
}
